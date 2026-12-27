//! Plants: a flower that opens, beans that sprout, leaves that wilt and turn, pores, bubbles of oxygen.

use std::f64::consts::PI;

use echo_bio::membranes;
use echo_core::math::Vec3;
use echo_core::rng::Rng;
use echo_core::units::{Pressure, Temperature};
use echo_light::integrator::Primitive;

use super::tools::{
    ALL, Lamina, SEED, Sheets, ball, blade_ground, heading, image, mix, picture, pinnate, sheet,
    smooth, times,
};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, fractal};
use crate::{Cx, Group, Parts, Phenomenon, input};

const ROOM: Light = Light::Bare(28.0, 190.0);
const UP: V = Vec3 {
    x: 0.0,
    y: 1.0,
    z: 0.0,
};

/// Curve through `p` (Catmull and Rom) with `n` steps for each piece.
fn curve(p: &[V], n: usize) -> Vec<V> {
    let at = |i: isize| p[i.clamp(0, p.len() as isize - 1) as usize];
    let mut out = Vec::new();
    for i in 0..p.len() as isize - 1 {
        let [a, b, c, d] = [at(i - 1), at(i), at(i + 1), at(i + 2)];
        for k in 0..n {
            let t = k as f64 / n as f64;
            out.push(
                (b * 2.0
                    + (c - a) * t
                    + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                    + (b * 3.0 - a - c * 3.0 + d) * (t * t * t))
                    * 0.5,
            );
        }
    }
    out.push(p[p.len() - 1]);
    out
}

// ---------------------------------------------------------------- flower

/// Length of a tepal, m, and thickness of its base, where it bends.
const TEPAL: (f64, f64) = (0.056, 0.9e-3);

/// Extra growth of the inner face of a tepal over the outer one after `seconds` in warm air: it runs to its
/// end like a first-order process, faster the warmer.
///
/// Terms: PH-14-065
fn inner_growth(seconds: f64, celsius: f64) -> f64 {
    // The inner tissue grows best at about 25 °C, the outer one at about 15 °C (after Wood 1953, J. Exp. Bot.
    // 4, 65; unverified). The curves here are bells of the width 9 K around these.
    let g = |best: f64| (-((celsius - best) / 9.0).powi(2)).exp();
    let drive = ((g(25.0) - g(15.0)) / 0.73).clamp(-1.0, 1.0);
    let pace = 1.0 / 2400.0 * 2f64.powf((celsius - 20.0) / 10.0);
    0.0150 * drive * (1.0 - (-pace * seconds).exp())
}

/// Angle by which a tepal turns outwards: a strip whose faces differ by the strain `e` bends by `e L / h`.
fn opening(strain: f64) -> f64 {
    strain * TEPAL.0 / TEPAL.1
}

/// Six tepals, stamens and pistil on the point `top` with the axis `axis`.
struct Flower {
    top: V,
    axis: V,
    open: f64,
    size: f64,
    seed: u64,
}

impl Flower {
    fn frame(&self) -> (V, V) {
        let a = self.axis.cross(v(0.0, 0.0, 1.0)).normalized();
        (a, a.cross(self.axis))
    }

    fn tepals(&self, s: &mut Sheets, part: impl Fn(u32) -> [f64; 4]) {
        let (a, b) = self.frame();
        for k in 0..6u32 {
            let inner = k % 2 == 0;
            let turn =
                PI / 3.0 * f64::from(k) + 0.09 * noise(self.seed, v(f64::from(k), 0.3, 0.0), 1);
            let (sn, cs) = turn.sin_cos();
            let (out, side) = (a * cs + b * sn, b * cs - a * sn);
            let more =
                self.open * (1.0 + 0.16 * noise(self.seed + 1, v(f64::from(k), 0.7, 0.0), 1));
            // Path in the plane of the axis: out at the foot, up, and in at the tip.
            let n = 48;
            let mut path = vec![(0.0035, 0.0)];
            for i in 0..n {
                let t = (f64::from(i) + 0.5) / f64::from(n);
                let shut = 1.25 * (1.0 - t / 0.30).max(0.0).powf(1.2) - 0.42 * smooth(0.25, 1.0, t);
                // It bends most near its foot.
                let lean = shut + more * smooth(0.0, 0.45, t) * (1.0 + 0.25 * t);
                let (r, y) = path[path.len() - 1];
                let step = TEPAL.0 * self.size / f64::from(n);
                path.push((r + step * lean.sin(), y + step * lean.cos()));
            }
            let gap = if inner { -0.0009 } else { 0.0007 };
            let seed = self.seed + 10 + u64::from(k);
            s.add([26, 44], part(k), |u, w| {
                let q = w * f64::from(n);
                let i = (q as usize).min(n as usize - 1);
                let f = q - i as f64;
                let (r0, y0) = path[i];
                let (r1, y1) = path[i + 1];
                let (r, y) = (r0 + (r1 - r0) * f, y0 + (y1 - y0) * f);
                let wide = 0.0205 * self.size * tepal(w) * if inner { 1.06 } else { 0.96 };
                let x = 2.0 * u - 1.0;
                // The tepal is rolled around the axis; an open one is flatter.
                let roll = (r * 1.02).max(0.015 * self.size) * (1.0 + 0.7 * more.max(0.0));
                let t = x * wide / roll;
                let ripple =
                    0.0010 * noise(seed, v(x * 1.3, w * 2.4, 0.0), 2) * smooth(0.1, 0.8, w);
                let ridge = -0.0008 * (-(x / 0.10).powi(2)).exp() * w;
                let r = r + gap + ripple + ridge - 0.0014 * x * x * w;
                self.top
                    + self.axis * (y * 1.0)
                    + out * (r - roll + roll * t.cos())
                    + side * (roll * t.sin())
            });
        }
    }

    /// Stamens (threads, anthers) and pistil.
    fn heart(&self) -> [Surf; 3] {
        let (a, b) = self.frame();
        let mut out = [Surf::default(), Surf::default(), Surf::default()];
        for k in 0..6u32 {
            let (sn, cs) = (PI / 3.0 * (f64::from(k) + 0.5)).sin_cos();
            let d = a * cs + b * sn;
            let p = |r: f64, y: f64| self.top + (d * r + self.axis * y) * self.size;
            let r = 0.0085 + 0.004 * self.open.max(0.0);
            out[0].add(Surf::tube(
                &curve(&[p(0.003, 0.001), p(0.7 * r, 0.006), p(r, 0.013)], 5),
                8,
                |i| 0.0010 - 0.00005 * i as f64,
            ));
            out[1].add(Surf::tube(
                &curve(&[p(r, 0.012), p(1.04 * r, 0.018), p(1.02 * r, 0.026)], 6),
                10,
                |i| 0.0016 * (1.0 - ((i as f64 - 6.0) / 7.0).powi(4)).max(0.05).sqrt(),
            ));
        }
        let p = |y: f64| self.top + self.axis * (y * self.size);
        out[2].add(Surf::tube(
            &[p(0.0), p(0.008), p(0.017), p(0.020)],
            14,
            |i| [0.0034, 0.0039, 0.0030, 0.0028][i],
        ));
        for k in 0..3u32 {
            let (sn, cs) = (2.0 * PI / 3.0 * f64::from(k)).sin_cos();
            out[2].add(ball(
                p(0.0212) + (a * cs + b * sn) * 0.0024,
                v(0.0026, 0.0017, 0.0026),
                10,
            ));
        }
        out
    }
}

/// Half width of a tepal over the widest.
fn tepal(w: f64) -> f64 {
    let foot = 0.34 + 0.66 * smooth(0.0, 0.5, w);
    foot * (1.0 - ((w - 0.5) / 0.5).clamp(0.0, 1.0).powf(2.4))
        .max(0.0)
        .powf(0.55)
}

fn opening_flower(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF10);
    let warm = cx.get("temperature");
    let mut petals = Sheets::default();
    let mut threads = [Surf::default(), Surf::default(), Surf::default()];
    let mut stems = Surf::default();
    let mut leaves = Sheets::default();
    let vase = v(0.0, 0.0, 0.0);
    let (rim, high) = (0.021, 0.115);
    let spots: [(f64, f64, f64, f64); 5] = [
        (3.5, 0.205, 0.30, 1.0),
        (1.45, 0.190, 0.36, 0.96),
        (5.6, 0.262, 0.17, 1.06),
        (0.05, 0.175, 0.50, 0.92),
        (2.6, 0.245, 0.22, 1.0),
    ];
    for (k, (a, tall, lean, size)) in spots.into_iter().enumerate() {
        let u = |c| rng.uniform_f64(k as u32, 0, c);
        let d = v(a.cos(), 0.0, a.sin());
        let foot = vase + v(0.0, 0.012, 0.0) - d * 0.012;
        let edge = vase + d * (0.62 * rim) + UP * high;
        let top = edge + d * ((tall - high) * lean * 1.6) + UP * (tall - high);
        let axis = (UP + d * (0.55 * lean)).normalized();
        let path = curve(
            &[
                foot,
                edge,
                (edge + top) * 0.5 - d * 0.004,
                top - axis * 0.012,
                top,
            ],
            10,
        );
        stems.add(Surf::tube(&path, 14, |i| {
            0.0031 + 0.0012 * smooth(0.93, 1.0, i as f64 / (path.len() - 1) as f64)
        }));
        // Flowers of one bunch are not all of one age.
        let late = 1500.0 * u(1);
        let f = Flower {
            top,
            axis,
            open: opening(inner_growth((cx.time - late).max(0.0), warm)),
            size: size * (0.96 + 0.08 * u(2)),
            seed: seed + 100 * k as u64,
        };
        f.tepals(&mut petals, |i| {
            [0.25 * f64::from((i + 2 * k as u32) % 4), 0.0, 0.25, 1.0]
        });
        for (all, part) in threads.iter_mut().zip(f.heart()) {
            all.add(part);
        }
        // Two leaves out of the vase.
        for j in 0..2u32 {
            let b = a + 0.9 + 2.3 * f64::from(j) + 0.5 * u(4 + j);
            let e = v(b.cos(), 0.0, b.sin());
            let leaf = Lamina {
                base: vase + e * (0.55 * rim) + UP * (high - 0.015),
                dir: heading(b, 0.20 + 0.25 * u(6 + j)),
                up: (UP * 0.3 - e).normalized(),
                long: 0.095 + 0.035 * u(8 + j),
                half: 0.0125 + 0.004 * u(10 + j),
                bend: -(0.7 + 0.9 * u(12 + j)),
                fold: 0.45,
                wave: 0.004,
                seed: seed + 60 + 2 * k as u64 + u64::from(j),
            };
            leaves.add([14, 50], ALL, |x, w| {
                leaf.at(x, w, |w| (PI * (0.22 + 0.78 * w)).sin().max(0.0).powf(0.8))
            });
        }
    }
    // Four different tepals side by side.
    let petal = picture([2048, 512], |a, w| {
        let k = (4.0 * a).floor();
        let x = 2.0 * (4.0 * a - k) - 1.0;
        let streak = noise(seed + 40, v(x * 16.0, w * 1.3 + 9.0 * k, 0.0), 3);
        let fine = noise(seed + 41, v(x * 55.0, w * 3.0 + 9.0 * k, 0.0), 2);
        let deep = [0.60, 0.045, 0.055];
        let pale = [0.86, 0.30, 0.22];
        let edge =
            smooth(0.45, 1.0, x.abs()) * 0.55 + 0.30 * (w - 0.5) + 0.20 * streak + 0.10 * fine;
        let c = mix(deep, pale, edge.clamp(0.0, 1.0));
        // The foot is yellow with a feathered end; the rib keeps some green.
        let foot = smooth(0.30, 0.08, w + 0.10 * streak + 0.06 * fine);
        let c = mix(c, [0.82, 0.66, 0.12], foot);
        mix(
            c,
            [0.55, 0.40, 0.16],
            0.35 * (-(x / 0.05).powi(2)).exp() * (1.0 - 0.7 * w),
        )
    })?;
    let green = picture([512, 512], |a, w| {
        let x = 2.0 * a - 1.0;
        let line = noise(seed + 42, v(x * 26.0, w * 1.0, 0.0), 3);
        let c = mix(
            [0.075, 0.175, 0.085],
            [0.17, 0.30, 0.15],
            0.5 + 0.5 * line + 0.25 * w,
        );
        mix(c, [0.30, 0.42, 0.22], 0.6 * smooth(0.94, 1.0, x.abs()))
    })?;
    let mut parts = vec![
        petals.made(&petal, blade_ground(0.42, 6e-5, 0.36, 1501)?, false)?,
        leaves.made(&green, blade_ground(0.42, 5e-5, 0.22, 1504)?, false)?,
        stems.round(stuff::glaze([0.21, 0.36, 0.13], 0.42, 1507)?)?,
    ];
    let [a, b, c] = threads;
    parts.push(a.round(stuff::glaze([0.62, 0.52, 0.16], 0.5, 1510)?)?);
    parts.push(b.round(stuff::plaster([0.055, 0.025, 0.045], 1512)?)?);
    parts.push(c.round(stuff::glaze([0.50, 0.56, 0.20], 0.4, 1514)?)?);
    // Stoneware vase.
    let wall = [
        (0.0, 0.0005),
        (0.026, 0.0005),
        (0.029, 0.003),
        (0.034, 0.020),
        (0.0355, 0.040),
        (0.033, 0.062),
        (0.026, 0.084),
        (0.0212, 0.099),
        (0.0215, 0.109),
        (0.0245, high),
        (0.0232, high + 0.0012),
        (0.0195, 0.108),
        (0.0185, 0.098),
        (0.023, 0.080),
        (0.0, 0.070),
    ];
    let wall = curve(&wall.map(|(r, y)| v(r, y, 0.0)), 7);
    let wall: Vec<(f64, f64)> = wall.iter().map(|p| (p.x.max(0.0), p.y)).collect();
    parts.push(Surf::lathe(&wall, 120).round(stuff::glaze([0.42, 0.47, 0.46], 0.16, 1517)?)?);
    Ok(parts.into())
}

pub(super) const OPENING_FLOWER: Phenomenon = Phenomenon {
    id: "opening_flower",
    label: "開くチューリップ",
    group: Group::Life,
    terms: &["PH-14-065"],
    about: "涼しい所から暖かい部屋に入れたチューリップが開く。花びらの内側の面が外側の面より速く伸び、その差（最大 1.5 %）で根元から外へ曲がる。曲がる角は 差 × 長さ ÷ 厚さ。伸びの速さと温度の関係は代表値（未照合）。花びらの形、すじの色、茎の並びは決めたもので、花ごとの遅れは乱数",
    inputs: &[
        input("temperature", "部屋の気温", "°C", 23.0, 5.0, 32.0),
        SEED,
    ],
    duration: Some(9000.0),
    view: View::new([0.08, 0.40, 0.46], [0.0, 0.185, 0.0], 26.0, ROOM),
    build: opening_flower,
};

// ---------------------------------------------------------------- beans

/// Heat sum above the base temperature, K·day.
///
/// Terms: PH-14-064
fn heat_sum(days: f64, celsius: f64, base: f64) -> f64 {
    (celsius - base).max(0.0) * days.max(0.0)
}

/// Heat sum at which the root breaks the coat, K·day (as in the lab of `echo-bio`).
const SPROUT: f64 = 60.0;

/// Lengths (m) and openings of a seedling at a heat sum.
#[derive(Debug, Clone, Copy)]
struct Stage {
    root: f64,
    stem: f64,
    /// 0 for a bent hook, 1 for a straight neck.
    straight: f64,
    leaf: f64,
    swell: f64,
}

fn stage(sum: f64) -> Stage {
    let g = sum - SPROUT;
    Stage {
        root: 0.098 * (1.0 - (-(g.max(0.0)) / 70.0).exp()),
        stem: 0.115 / (1.0 + (-(g - 62.0) / 13.0).exp()) - 0.115 / (1.0 + (62.0f64 / 13.0).exp()),
        straight: smooth(58.0, 88.0, g),
        leaf: smooth(72.0, 135.0, g),
        swell: smooth(0.0, 0.5 * SPROUT, sum),
    }
}

fn germination(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xBEA);
    let days = cx.time / 86_400.0;
    let (top, half, deep) = (0.135, 0.150, 0.030);
    let ground = |x: f64, z: f64| top + 0.0035 * noise(seed + 1, v(x, 0.0, z) * 55.0, 5);
    let (mut roots, mut stems, mut beans, mut coats) = (
        Surf::default(),
        Surf::default(),
        Surf::default(),
        Surf::default(),
    );
    let mut leaves = Sheets::default();
    let n = 7;
    for k in 0..n {
        let u = |c| rng.uniform_f64(k as u32, 1, c);
        // Sown one after the other.
        let age = days - cx.get("apart") * k as f64;
        let s = stage(heat_sum(age, cx.get("temperature"), cx.get("base")) * (0.94 + 0.12 * u(0)));
        let x = half * (-0.82 + 1.64 * k as f64 / (n - 1) as f64) + 0.004 * (u(1) - 0.5);
        let bean = v(x, top - 0.030 + 0.004 * (u(2) - 0.5), 0.0005);
        let size = 0.0062 * (0.80 + 0.20 * s.swell);
        let tip = u(3) - 0.5;
        // Root with side roots, against the front of the soil.
        if s.root > 5e-4 {
            let step = 0.0015;
            let mut p = bean + v(0.004, -0.002, 0.002);
            let mut path = vec![p];
            for i in 0..(s.root / step) as usize {
                let t = i as f64 * step;
                let wander = 0.55 * noise(seed + 20 + k as u64, v(t * 90.0, 0.0, 0.0), 3);
                let first = (1.0 - t / 0.012).max(0.0) * 1.1;
                p = p + v((wander + first).sin(), -(wander + first).cos(), 0.0) * step;
                if p.y < 0.012 {
                    break;
                }
                path.push(p);
            }
            let m = path.len();
            roots.add(Surf::tube(&path, 9, |i| {
                let left = (m - 1 - i) as f64 * step;
                0.0011
                    * (0.45 + 0.55 * smooth(0.0, 0.05, left))
                    * smooth(-0.001, 0.003, left).max(0.15)
            }));
            for (i, p) in path.iter().enumerate().skip(4) {
                let left = (m - 1 - i) as f64 * step;
                let q = |c| rng.uniform_f64((k * 400 + i) as u32, 2, c);
                if left < 0.022 || q(0) > 0.62 {
                    continue;
                }
                let long = (0.55 * (left - 0.022)).min(0.030) * (0.4 + 0.6 * q(1));
                let way = if q(2) < 0.5 { -1.0 } else { 1.0 };
                let side: Vec<V> = (0..=12)
                    .map(|j| {
                        let t = f64::from(j) / 12.0;
                        let w = 0.003 * noise(seed + 30, *p * 300.0 + v(3.0 * t, 0.0, 0.0), 2);
                        *p + v(way * long * t, -0.45 * long * t * t - w * t, 0.0006 * t)
                    })
                    .collect();
                roots.add(Surf::tube(&side, 6, |j| 0.00036 * (1.0 - 0.06 * j as f64)));
            }
        }
        // Stem: an arch that pulls the seed leaves up and then straightens.
        let lift = s.stem;
        let neck = bean + v(0.0, 0.004, 0.0);
        let hook = PI * (1.0 - s.straight) * smooth(0.0, 0.006, lift);
        let sway = 0.10 * tip;
        let mut path = vec![neck];
        let mut angle;
        let m = 60;
        let arch = 0.020f64.min(0.7 * lift.max(1e-4));
        let long = lift + 0.5 * arch;
        for i in 0..m {
            let t = f64::from(i) / f64::from(m) * long;
            angle = sway * (t / 0.04).min(1.0)
                + hook * smooth(long - arch, long, t)
                + 0.06 * noise(seed + 50 + k as u64, v(t * 40.0, 0.0, 0.0), 2);
            let p = path[path.len() - 1];
            path.push(p + v(angle.sin(), angle.cos(), 0.0) * (long / f64::from(m)));
        }
        if lift > 0.001 {
            stems.add(Surf::tube(&path, 12, |i| 0.0018 - 0.0004 * i as f64 / 60.0));
        }
        let (head, aim) = if lift > 0.001 {
            let p = path[path.len() - 1];
            (p, (p - path[path.len() - 3]).normalized())
        } else {
            (bean, v(0.3 * tip, 1.0, 0.0).normalized())
        };
        let across = v(0.0, 0.0, 1.0);
        let flat = across.cross(aim).normalized();
        // Two seed leaves: half of a bean each; the coat splits and falls.
        let gape = 0.75 * smooth(0.55, 1.0, s.straight);
        for side in [-1.0, 1.0] {
            let d = (aim * gape.cos() + flat * (side * gape.sin())).normalized();
            let nrm = d.cross(across).normalized() * -side;
            let c = head + d * (0.9 * size) + nrm * (0.30 * size);
            let mut b = ball(v(0.0, 0.0, 0.0), v(1.0, 1.0, 1.0), 26);
            b.map(|p| {
                // Kidney: the inner edge is hollow.
                let bow = 0.22 * (1.0 - p.x * p.x);
                let y = if p.y < 0.0 { 0.35 * p.y } else { p.y };
                c + d * (1.28 * size * p.x)
                    + nrm * (0.44 * size * y)
                    + across * (size * (0.72 * p.z - bow * 0.35))
            });
            if s.straight > 0.05 {
                beans.add(b);
            } else {
                coats.add(b);
            }
        }
        // First true leaves.
        if s.leaf > 0.02 {
            let start = head + aim * (0.4 * size);
            let shoot = start + aim * (0.032 * s.leaf);
            stems.add(Surf::tube(
                &[start, (start + shoot) * 0.5, shoot],
                8,
                |_| 0.00085,
            ));
            for side in [-1.0, 1.0] {
                let a = 0.5 + 1.2 * u(5) + if side > 0.0 { 0.0 } else { PI };
                let out = v(a.cos(), 0.0, a.sin() * 0.8);
                let dir = (out + aim * (0.9 - 0.55 * s.leaf)).normalized();
                let stalk = shoot + dir * (0.013 * s.leaf);
                stems.add(Surf::tube(&[shoot, stalk], 7, |_| 0.0006));
                let leaf = Lamina {
                    base: stalk,
                    dir,
                    up: (aim - dir * aim.dot(dir)).normalized(),
                    long: 0.044 * s.leaf,
                    half: 0.021 * s.leaf,
                    bend: 0.75,
                    fold: 0.35,
                    wave: 0.0022 * s.leaf,
                    seed: seed + 70 + k as u64,
                };
                leaves.add([22, 26], ALL, |x, w| {
                    leaf.at(x, w, |w| {
                        // Heart: widest near the stalk, long tip.
                        (w * 12.0).min(1.0).powf(0.5) * (1.0 - w).powf(0.72) * (1.0 + 1.1 * w)
                    })
                });
            }
        }
    }
    let foliage = leaf_picture(
        seed + 80,
        [0.085, 0.215, 0.035],
        [0.20, 0.36, 0.075],
        7.0,
        0.42,
    )?;
    let mut soil = Surf::grid(520, 230, false, |u, w| {
        let (x, y) = (half * (2.0 * u - 1.0), 0.004 + w * (top - 0.004));
        let y = y + smooth(0.9, 1.0, w) * (ground(x, 0.0) - top);
        v(
            x,
            y,
            -0.0010 - 0.0016 * (1.0 + noise(seed + 2, v(x, y, 0.0) * 260.0, 4)),
        )
    });
    soil.add(Surf::grid(420, 90, false, |u, w| {
        let (x, z) = (half * (2.0 * u - 1.0), -0.0012 - 2.0 * deep * w);
        v(x, ground(x, z), z)
    }));
    // Crumbs and small stones on the ground.
    let mut crumbs = Surf::default();
    for i in 0..260u32 {
        let u = |c| rng.uniform_f64(i, 3, c);
        let (x, z) = (half * (2.0 * u(0) - 1.0) * 0.98, -0.002 - 2.0 * deep * u(1));
        let r = 0.0006 + 0.0022 * u(2).powi(3);
        let mut b = ball(v(x, ground(x, z) + 0.4 * r, z), v(r, 0.7 * r, 0.85 * r), 7);
        b.map(|p| p + UP * (0.3 * r * noise(seed + 3, p * (0.9 / r), 2)));
        crumbs.add(b);
    }
    let mut frame = Surf::default();
    let t = 0.009;
    for (a, b) in [
        (
            v(-half - t, 0.0, -2.0 * deep - t),
            v(-half, top + 0.012, 0.006),
        ),
        (
            v(half, 0.0, -2.0 * deep - t),
            v(half + t, top + 0.012, 0.006),
        ),
        (v(-half, 0.0, -2.0 * deep - t), v(half, 0.010, 0.006)),
        (
            v(-half, 0.010, -2.0 * deep - t),
            v(half, top + 0.012, -2.0 * deep),
        ),
    ] {
        frame.add(Surf::block(a, b, 0.0012));
    }
    let mut parts = vec![
        soil.round(stuff::soil(cx.get("wet"), 1531)?)?,
        crumbs.round(stuff::soil(0.3 * cx.get("wet"), 1533)?)?,
        frame.with(stuff::pine(0.35, 1535)?)?,
    ];
    if !roots.t.is_empty() {
        parts.push(roots.round(stuff::glaze([0.76, 0.70, 0.56], 0.5, 1537)?)?);
    }
    if !stems.t.is_empty() {
        parts.push(stems.round(stuff::glaze([0.36, 0.47, 0.17], 0.42, 1539)?)?);
    }
    if !beans.t.is_empty() {
        parts.push(beans.round(stuff::glaze([0.50, 0.53, 0.22], 0.42, 1541)?)?);
    }
    if !coats.t.is_empty() {
        parts.push(coats.round(stuff::glaze([0.34, 0.12, 0.065], 0.22, 1543)?)?);
    }
    if !leaves.s.t.is_empty() {
        parts.push(leaves.made(&foliage, blade_ground(0.42, 1e-4, 0.36, 1545)?, false)?);
    }
    Ok(parts.into())
}

/// Leaf with a net of veins, tinted from `deep` to `pale`.
fn leaf_picture(
    seed: u64,
    deep: [f64; 3],
    pale: [f64; 3],
    pairs: f64,
    slant: f64,
) -> Result<std::sync::Arc<echo_light::integrator::texture::Image>, String> {
    picture([512, 512], |a, w| {
        leaf_colour(seed, deep, pale, pairs, slant, 2.0 * a - 1.0, w)
    })
}

fn leaf_colour(
    seed: u64,
    deep: [f64; 3],
    pale: [f64; 3],
    pairs: f64,
    slant: f64,
    x: f64,
    w: f64,
) -> [f64; 3] {
    let vein = pinnate(x, w, pairs, slant);
    let net = noise(seed, v(x * 24.0, w * 30.0, 0.0), 3).abs();
    let blotch = noise(seed + 1, v(x * 3.0, w * 3.0, 0.0), 3);
    let c = mix(
        deep,
        pale,
        0.35 + 0.30 * blotch + 0.35 * (0.16 - net).max(0.0) / 0.16,
    );
    mix(c, times(pale, 1.35), 0.8 * vein)
}

pub(super) const GERMINATION: Phenomenon = Phenomenon {
    id: "germination",
    label: "豆の発芽（土の断面）",
    group: Group::Life,
    terms: &["PH-14-064"],
    about: "日を置いて順にまいたインゲンを、前の板を外した箱で見る。限界の温度を超えた分の積算（60 K·日）で根が皮を破り、根が下へ伸び、曲がった茎が子葉を持ち上げ、まっすぐになって本葉が開く。積算の後の長さの曲線は決めた形で、代表値（未照合）。根の曲がりと側根の場所は乱数。水の量は芽の速さに入れない",
    inputs: &[
        input("temperature", "土の温度", "°C", 22.0, 5.0, 32.0),
        input("base", "育つ限界の温度", "°C", 8.0, 0.0, 15.0),
        input("apart", "まく間隔", "日", 1.35, 0.0, 5.0),
        input("wet", "土の湿り", "1", 0.55, 0.0, 1.0),
        SEED,
    ],
    duration: Some(24.0 * 86_400.0),
    view: View::new([0.05, 0.215, 0.62], [0.0, 0.128, -0.01], 26.0, ROOM),
    build: germination,
};

// ---------------------------------------------------------------- pores

/// Water that a leaf with 200 pores per mm² of the length 10 µm and the width `wide` loses into air of the
/// relative humidity `rh` at 25 °C, mol m⁻² s⁻¹. Vapour diffuses through the pore, spreads out in front of it
/// and crosses the still air at the leaf (as in the lab of `echo-bio`).
///
/// Terms: PH-14-060, PH-14-061
// ---------------------------------------------------------------- mimosa

/// Turgor (MPa) that is left in the lower half of a joint `t` seconds after the signal came: the cells let
/// their salts out within a second (`tau`), and the water follows.
///
/// Terms: PH-14-062
fn joint(t: f64, tau: f64) -> f64 {
    // 500 mol/m³ of dissolved things, of which 40 % leave (orders of magnitude, unverified).
    let sap = |c: f64| {
        let c = echo_core::units::Quantity::new(c);
        -membranes::solute_potential(c, 1.0, Temperature::new(298.15)).value() * 1e-6
    };
    let left = 1.0 - 0.4 * (1.0 - (-t.max(0.0) / tau).exp());
    // The water of the tissue around is held with 0.2 MPa.
    (sap(500.0 * left) - 0.2).max(0.0)
}

/// Turn of a joint (rad) from open to closed: both halves press against each other like equal springs, and it
/// stops when the parts it moves touch, at `most`.
fn folded(t: f64, tau: f64, most: f64) -> f64 {
    let full = joint(-1.0, tau);
    let lost = 1.0 - joint(t, tau) / full;
    // Closed when a third of the pressure is gone.
    most * (lost / 0.33).min(1.0)
}

fn mimosa(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let speed = 1e-3 * cx.get("speed");
    let tau = 0.8;
    let touch = 0.8;
    let mut leaves = Sheets::default();
    let mut stalks = Surf::default();
    let rng = Rng::new(seed, 0x313);
    let mut parts = Vec::new();
    // Stem with leaves on alternate sides; only the first one is touched, at the tip of its second arm.
    let stem = |t: f64| v(0.012 * (3.0 * t).sin(), 0.05 + 0.17 * t, -0.012 * t);
    let path: Vec<V> = (0..=30).map(|i| stem(f64::from(i) / 30.0)).collect();
    stalks.add(Surf::tube(&path, 12, |i| 0.0021 - 0.00003 * i as f64));
    // Azimuth, place on the stem, length of the stalk, touched.
    let fronds = [
        (0.75f64, 0.66, 0.060, true),
        (3.35, 0.74, 0.056, false),
        (2.15, 0.52, 0.058, false),
        (5.2, 0.84, 0.050, false),
        (4.1, 0.40, 0.062, false),
        (1.7, 0.95, 0.036, false),
        (5.9, 0.28, 0.058, false),
        (3.0, 0.20, 0.050, false),
        (0.1, 0.985, 0.026, false),
    ];
    for (f, (azimuth, on, stalk, touched)) in fronds.into_iter().enumerate() {
        let u = |j: u32, c: u32| rng.uniform_f64(j, f as u32, c);
        let foot = stem(on);
        let arm = 0.070 * (0.85 + 0.3 * u(0, 0)) * (stalk / 0.06f64).sqrt();
        // Time since the signal passed a place at the distance `d` along the way from the tip.
        let since = |d: f64| {
            if touched {
                cx.time - touch - d / speed
            } else {
                -1.0
            }
        };
        let droop = folded(since(arm + stalk), tau, 0.95);
        let out = v(azimuth.cos(), 0.0, azimuth.sin());
        let up = 0.62 - droop;
        let dir = out * up.cos() + UP * up.sin();
        let bow = |t: f64| foot + dir * (stalk * t) - UP * (0.10 * stalk * t * t);
        let path: Vec<V> = (0..=16).map(|i| bow(f64::from(i) / 16.0)).collect();
        stalks.add(Surf::tube(
            &path,
            9,
            |i| if i < 2 { 0.00125 } else { 0.0008 },
        ));
        let end = bow(1.0);
        let side = out.cross(UP).normalized();
        for (k, spread) in [-0.75f64, -0.25, 0.25, 0.75].into_iter().enumerate() {
            // The way to the other arms leads through the end of the stalk.
            let hit = k == 1;
            let near = folded(since(arm), tau, 0.65);
            let wide = spread * (1.0 - near);
            let low = (up * 0.35 - 0.12).min(0.3);
            let along = (out * wide.cos() + side * wide.sin()) * low.cos() + UP * low.sin();
            let across = along.cross(UP).normalized();
            let over = across.cross(along).normalized();
            let rib = |t: f64| end + along * (arm * t) - UP * (0.22 * arm * t * t);
            let path: Vec<V> = (0..=20).map(|i| rib(f64::from(i) / 20.0)).collect();
            stalks.add(Surf::tube(&path, 7, |i| 0.00050 - 0.000012 * i as f64));
            let pairs = 17u32;
            for j in 0..pairs {
                let t = 0.10 + 0.90 * f64::from(j) / f64::from(pairs - 1);
                let d = if hit { arm * (1.0 - t) } else { arm + arm * t };
                let x = folded(since(d), tau, 1.0);
                for h in [-1.0, 1.0] {
                    let own = |c| u(100 + 40 * k as u32 + 2 * j + u32::from(h > 0.0), c);
                    // From flat out to upright, leaning to the tip, face to face.
                    let lift = 0.06 + 0.10 * own(0) + (1.36 - 0.10 * own(0)) * x;
                    let fore = 0.16 + 0.62 * x;
                    let flat = across * (h * lift.cos()) + over * lift.sin();
                    let dir = (flat * fore.cos() + along * fore.sin()).normalized();
                    let face = over * lift.cos() - across * (h * lift.sin());
                    let long =
                        0.0088 * (1.0 - 0.45 * (2.0 * t - 1.0).powi(4)) * (0.92 + 0.16 * own(1));
                    let leaf = Lamina {
                        base: rib(t) + across * (h * 0.0005) + over * 0.0002,
                        dir,
                        up: face,
                        long,
                        half: 0.00135,
                        bend: 0.15 + 0.2 * own(2),
                        fold: 0.05,
                        wave: 0.0002,
                        seed: seed + 3,
                    };
                    leaves.add([6, 12], ALL, |a, w| {
                        leaf.at(a, w, |w| {
                            (1.0 - (2.0 * w - 1.0).abs().powf(3.2)).max(0.0).sqrt()
                        })
                    });
                }
            }
        }
    }
    // Pot with soil.
    let wall = [
        (0.0, 0.001),
        (0.030, 0.001),
        (0.032, 0.004),
        (0.041, 0.058),
        (0.044, 0.059),
        (0.0455, 0.062),
        (0.0455, 0.071),
        (0.0445, 0.072),
        (0.041, 0.072),
        (0.040, 0.064),
        (0.0, 0.062),
    ];
    parts.push(Surf::lathe(&wall, 100).round(stuff::glaze([0.42, 0.40, 0.36], 0.35, 1661)?)?);
    let soil = Surf::grid(110, 50, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let q = v(0.0408 * (1.0 - w) * c, 0.0, -0.0408 * (1.0 - w) * s);
        q + UP * (0.066 + 0.0030 * noise(seed + 1, q * 130.0, 4))
    });
    parts.push(soil.round(stuff::soil(0.5, 1663)?)?);
    let green = picture([128, 384], |a, w| {
        let x = 2.0 * a - 1.0;
        leaf_colour(
            seed + 5,
            [0.045, 0.135, 0.022],
            [0.10, 0.24, 0.045],
            7.0,
            0.3,
            x,
            w,
        )
    })?;
    parts.push(leaves.made(&green, blade_ground(0.40, 5e-5, 0.30, 1665)?, false)?);
    parts.push(stalks.round(stuff::glaze([0.25, 0.24, 0.09], 0.40, 1667)?)?);
    Ok(parts.into())
}

pub(super) const MIMOSA: Phenomenon = Phenomenon {
    id: "mimosa",
    label: "触れると閉じるオジギソウ",
    group: Group::Life,
    terms: &["PH-14-062"],
    about: "0.8 秒に手前の葉の先に触れる（指は描かない）。知らせが葉の軸を伝わり、着いた所から順に、小葉の付け根のふくらみ（葉枕）の片側の細胞が塩類と水を出して膨圧を失い、反対側の細胞に押されて小葉が閉じ、最後に葉柄が下がる。膨圧はファントホッフの式、角度は両側をばねとしたつり合い。知らせの速さ 25 mm/s、塩類の減り方、閉じきる膨圧は桁の代表値（未照合）。葉の形と閉じた角度は決めた形",
    inputs: &[
        input("speed", "知らせの伝わる速さ", "mm/s", 25.0, 5.0, 100.0),
        SEED,
    ],
    duration: Some(9.0),
    view: View::new([0.10, 0.315, 0.26], [0.022, 0.158, 0.015], 32.0, ROOM),
    build: mimosa,
};

#[cfg(test)]
fn water_loss(wide: f64, rh: f64) -> f64 {
    let area = PI * 5e-6 * 0.5 * wide;
    if area <= 0.0 {
        return 0.0;
    }
    let pores = 2.0e8 * 2.5e-5 * area / (2.0e-5 + 0.5 * (PI * area).sqrt());
    let vapour = 3169.0 / (461.5 * 298.15) * (1.0 - rh);
    vapour / (1.0 / pores + 1.0 / 0.02) / 0.018
}

/// Width of the pore between guard cells with the turgor `bar`: about 1 µm for each 2 bar above the push of
/// the neighbours, up to 7 µm (order of magnitude after Franks et al. 1998; unverified).
fn pore_width(bar: f64) -> f64 {
    7.0e-6 * (1.0 - (-(bar - 4.0).max(0.0) / 11.0).exp())
}

fn leaf_stomata(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x570);
    let um = 1e-6;
    let (a, b) = (150.0, 118.0);
    // Turgor of the guard cells follows the light with a time constant of ten minutes.
    let bar = 3.0 + cx.get("light") * 17.0 * (1.0 - (-cx.time / 600.0).exp());
    let open = pore_width(bar) / um;
    // Pores keep a distance: one cell at least lies between two of them.
    let mut pores: Vec<[f64; 4]> = Vec::new();
    for i in 0..3000u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        let (x, z) = (1.15 * a * (2.0 * u(0) - 1.0), 1.15 * b * (2.0 * u(1) - 1.0));
        if pores.iter().all(|p| (p[0] - x).hypot(p[1] - z) > 54.0) {
            pores.push([x, z, PI * u(2), 0.85 + 0.3 * u(3)]);
        }
    }
    // Pavement cells grow around jittered points; their walls run in waves and interlock.
    let cell = 34.0;
    let warp = |x: f64, z: f64| {
        let q = v(x, 0.0, z) * (1.0 / 13.0);
        (
            x + 7.5 * noise(seed + 5, q, 1),
            z + 7.5 * noise(seed + 6, q + v(31.0, 7.0, 0.0), 1),
        )
    };
    let site = |i: i64, j: i64| {
        let u = |c: u32| rng.uniform_f64((i + 500) as u32, (j + 500) as u32, 20 + c);
        (
            (i as f64 + 0.85 * u(0)) * cell,
            (j as f64 + 0.85 * u(1)) * cell * 0.9,
        )
    };
    // Distance to the wall and the number of the cell.
    let wall = |x: f64, z: f64| {
        let (p, q) = warp(x, z);
        let (i0, j0) = ((p / cell).floor() as i64, (q / (0.9 * cell)).floor() as i64);
        let (mut best, mut next, mut id) = (f64::MAX, f64::MAX, 0u32);
        for i in i0 - 2..=i0 + 2 {
            for j in j0 - 2..=j0 + 2 {
                let (sx, sz) = site(i, j);
                let d = (p - sx).hypot(q - sz);
                if d < best {
                    next = best;
                    best = d;
                    id = ((i + 500) * 1000 + j) as u32;
                } else if d < next {
                    next = d;
                }
            }
        }
        (0.5 * (next - best), id)
    };
    // Pair of guard cells: distance to the middle line of a bent sausage, and what lies in its middle.
    let guard = |x: f64, z: f64| -> Option<(f64, f64, f64)> {
        let p = pores.iter().min_by(|p, q| {
            (p[0] - x)
                .hypot(p[1] - z)
                .total_cmp(&(q[0] - x).hypot(q[1] - z))
        })?;
        let (s, c) = p[2].sin_cos();
        let (dx, dz) = ((x - p[0]) / p[3], (z - p[1]) / p[3]);
        let (l, t) = (dx * c + dz * s, dz * c - dx * s);
        if l.abs() > 20.0 || t.abs() > 16.0 {
            return None;
        }
        // The middle lines are arcs that meet at the ends, 4.2 µm thick at the waist.
        let q = (l / 12.5).clamp(-1.0, 1.0);
        let gap = 0.5 * open * (1.0 - q * q);
        let line = gap + 4.4 * (1.0 - q.powi(4)).max(0.0).sqrt();
        let beyond = (l.abs() - 12.5).max(0.0);
        let d = (t.abs() - line).hypot(beyond);
        let slit = gap - t.abs() - 4.0 * beyond;
        Some((4.6 - d, slit, t.abs() - line))
    };
    let height = |x: f64, z: f64| {
        let (w, id) = wall(x, z);
        let puff = 3.0 + 2.5 * rng.uniform_f64(id, 9, 0);
        let mut y =
            puff * (1.0 - (-w / 3.2).exp()) + 0.30 * noise(seed + 7, v(x, 0.0, z) * 0.35, 3);
        if let Some((d, slit, _)) = guard(x, z) {
            // The neighbours slope down to the guard cells.
            y *= smooth(3.5, -7.0, d);
            if d > 0.0 {
                y = y.max(1.2 + 4.2 * (1.0 - ((4.6 - d) / 4.6).powi(2)).max(0.0).sqrt());
            }
            if slit > 0.0 {
                y = 1.0 - 9.0 * smooth(0.0, 1.6, slit);
            }
        }
        y
    };
    let rows = 850;
    let colour = |u: f64, w: f64| {
        let (x, z) = (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
        let (d, id) = wall(x, z);
        let own = rng.uniform_f64(id, 9, 1);
        // The epidermis is clear: the green comes from the tissue under it, out of focus.
        let deep = noise(seed + 8, v(x, 0.0, z) * 0.055, 3);
        let mut c = mix(
            [0.115, 0.235, 0.055],
            [0.29, 0.46, 0.13],
            0.5 + 0.8 * deep + 0.25 * (own - 0.5),
        );
        c = mix([0.46, 0.60, 0.27], c, smooth(0.0, 2.0, d));
        if let Some((d, slit, side)) = guard(x, z) {
            if d > 0.0 {
                // Guard cells hold green grains of 2 to 3 µm.
                let grains = noise(seed + 9, v(x, 0.0, z) * 0.62, 2);
                let body = mix(
                    [0.34, 0.52, 0.16],
                    [0.065, 0.19, 0.025],
                    smooth(-0.10, 0.35, grains),
                );
                c = mix(c, body, smooth(0.0, 1.0, d));
                c = mix(c, [0.55, 0.66, 0.34], 0.7 * smooth(-3.4, -4.3, side));
            }
            c = mix(c, [0.006, 0.014, 0.004], smooth(-0.3, 0.5, slit));
        }
        c
    };
    let mut ground = super::tools::ground(
        0.10,
        12.0 * um,
        1.43,
        stuff::grain(
            0.30,
            (0.1, 0.6),
            vec![fractal([9.0 * um; 3], 3, 0.10, 1551)],
        ),
        vec![fractal([2.2 * um; 3], 3, 0.16 * um, 1552)],
        1550,
    );
    ground.through = 0.25;
    let leaf = sheet(
        [1080, rows],
        |u, w| {
            let (x, z) = (a * (2.0 * u - 1.0), b * (1.0 - 2.0 * w));
            v(x, height(x, z), z) * um
        },
        [1536, 1208],
        colour,
        ground.made()?,
    )?;
    Ok(vec![leaf].into())
}

pub(super) const LEAF_STOMATA: Phenomenon = Phenomenon {
    id: "leaf_stomata",
    label: "葉の裏の気孔（実物の大きさ、幅 0.3 mm）",
    group: Group::Life,
    terms: &["PH-14-061"],
    about: "落射照明の顕微鏡で見る葉の裏。光が当たると孔辺細胞の膨圧が上がり、二つの細胞が反って間の孔が開く。膨圧と幅の関係は代表値（未照合）。蒸散の速さは孔の幅から計算できる（試験で確かめる）が、水蒸気は見えない。細胞の並び、壁の波、葉緑体の粒は乱数",
    inputs: &[
        input("light", "光の強さ（晴れの日を 1）", "1", 1.0, 0.0, 1.0),
        SEED,
    ],
    duration: Some(3000.0),
    view: View::new(
        [-1.5e-5, 4.2e-4, 1.35e-4],
        [0.0, 0.0, 4.0e-6],
        23.0,
        Light::Studio,
    ),
    build: leaf_stomata,
};

// ---------------------------------------------------------------- wilting

/// Turgor of the leaf cells (MPa) when the water in the soil is held with `soil` (MPa, below zero), from the
/// sap of the cells (0.35 mol/kg of dissolved things).
///
/// Terms: PH-14-062
fn turgor(soil: f64) -> f64 {
    let sap = echo_core::units::Quantity::new(350.0);
    let sap = membranes::solute_potential(sap, 1.0, Temperature::new(298.15)).value() * 1e-6;
    // On the way up another 0.2 MPa is lost.
    let leaf = soil - 0.2;
    let p = (leaf - sap).max(0.0);
    debug_assert!(
        p == 0.0
            || (membranes::water_potential(Pressure::new(sap), Pressure::new(p)).value() - leaf)
                .abs()
                < 1e-9
    );
    p
}

/// Water potential of a pot (MPa) `days` after the last watering: a loam dries by a tenth of its volume in
/// a day, `ψ = −ψₑ (θ/θₛ)^−b` (Campbell 1974) with the values for loam (Clapp & Hornberger 1978, unverified).
fn soil_potential(days: f64, share: f64) -> f64 {
    let theta = (1.0 - share * days).max(0.12);
    -4.7e-3 * theta.powf(-5.39)
}

/// Angles from the vertical along a stalk that carries a weight at its end. `load` is `W L² / (E I)`, `first`
/// the angle at the foot.
fn sag(load: f64, first: f64, n: usize) -> Vec<f64> {
    let ds = 1.0 / n as f64;
    let mut angle = vec![first; n];
    // The moment at `s` is the weight times the distance to the tip.
    for _ in 0..400 {
        let mut arm = 0.0;
        let mut arms = vec![0.0; n];
        for i in (0..n).rev() {
            arm += angle[i].sin() * ds;
            arms[i] = arm;
        }
        let mut a = first;
        for i in 0..n {
            a += load * arms[i] * ds;
            angle[i] += 0.15 * (a.min(PI) - angle[i]);
        }
    }
    angle
}

/// Pot with soil, and a plant with the turgor `p` (MPa). Returns the leaves on the picture.
fn potted(
    at: V,
    p: f64,
    wet: f64,
    seed: u64,
    leaves: &mut Sheets,
    stalks: &mut Surf,
) -> Result<Vec<Primitive>, String> {
    let rng = Rng::new(seed, 0x9017);
    let rim = 0.105;
    let wall = [
        (0.0, 0.001),
        (0.040, 0.001),
        (0.0425, 0.004),
        (0.0545, 0.080),
        (0.0555, 0.081),
        (0.0610, 0.082),
        (0.0625, 0.084),
        (0.0645, rim - 0.002),
        (0.0630, rim),
        (0.0585, rim),
        (0.0565, 0.090),
        (0.0, 0.088),
    ];
    let mut pot = Surf::lathe(&wall, 110);
    pot.map(|q| q + at);
    let mut soil = Surf::grid(120, 60, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let r = 0.0575 * (1.0 - w);
        let q = v(r * c, 0.0, -r * s);
        // Dry soil shrinks from the wall and cracks.
        q + UP
            * (0.094 + 0.004 * noise(seed + 1, q * 110.0, 4)
                - 0.004 * (1.0 - wet) * smooth(0.05, 0.0575, r))
    });
    soil.map(|q| q + at);
    // Stiffness: the pressed cells carry most, the wood of the stalks the rest.
    let full = 0.65;
    let firm = 0.10 + 0.90 * (p / full).min(1.2);
    let n = 30;
    for k in 0..19u32 {
        let u = |c| rng.uniform_f64(k, 0, c);
        let a = 2.4 * f64::from(k) + 0.5 * u(0);
        let t = f64::from(k) / 18.0;
        let long = (0.150 - 0.050 * t) * (0.85 + 0.3 * u(1));
        let first = 0.62 - 0.50 * t + 0.12 * (u(2) - 0.5);
        let angle = sag(0.55 / firm, first, n);
        let out = v(a.cos(), 0.0, a.sin());
        let mut q = at + UP * 0.093 + out * (0.012 * (1.0 - 0.6 * t));
        let mut path = vec![q];
        for x in &angle {
            q = q + (out * x.sin() + UP * x.cos()) * (long / n as f64);
            // A limp stalk lies on the rim and hangs along the pot.
            let r = v(q.x - at.x, 0.0, q.z - at.z);
            if r.norm() < 0.068 && q.y < at.y + rim + 0.004 {
                q.y = at.y + rim + 0.004;
            }
            q.y = q.y.max(at.y + 0.006);
            path.push(q);
        }
        stalks.add(Surf::tube(&path, 9, |i| {
            0.0021 - 0.0009 * i as f64 / n as f64
        }));
        let dir = (path[n] - path[n - 3]).normalized();
        let size = (0.080 - 0.022 * t) * (0.9 + 0.25 * u(3));
        // The blade hangs from its stalk; without pressure it folds along the rib and curls.
        let up = (UP - dir * dir.y) + out * (-0.35 * f64::from(u8::from(dir.y > 0.8)));
        let limp = 1.0 - firm.min(1.0);
        let leaf = Lamina {
            base: q,
            dir,
            up: if up.norm() > 0.05 {
                up.normalized()
            } else {
                out
            },
            long: size * (1.0 - 0.10 * limp),
            half: 0.30 * size,
            bend: 0.7 + 1.0 * limp + 0.3 * (u(4) - 0.5),
            fold: 0.22 - 1.25 * limp,
            wave: 0.004 + 0.012 * limp,
            seed: seed + 200 + u64::from(k),
        };
        let part = [0.5 * f64::from(k % 2), 0.0, 0.5, 1.0];
        leaves.add([24, 40], part, |x, w| {
            let mut q = leaf.at(x, w, |w| (PI * w.powf(0.72)).sin().max(0.0).powf(0.85));
            // Nothing sinks into the table.
            q.y =
                q.y.max(at.y + 0.0015 + 0.001 * noise(seed + 9, q * 90.0, 2).abs());
            q
        });
    }
    Ok(vec![
        pot.round(stuff::plaster([0.47, 0.205, 0.115], 1561)?)?,
        soil.round(stuff::soil(wet, 1563)?)?,
    ])
}

fn wilted_plant(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let days = cx.time / 86_400.0;
    let dry = soil_potential(days, 0.01 * cx.get("loss"));
    let mut leaves = Sheets::default();
    let mut stalks = Surf::default();
    let mut parts = potted(
        v(0.105, 0.0, 0.0),
        turgor(dry),
        smooth(-0.9, -0.01, dry),
        seed,
        &mut leaves,
        &mut stalks,
    )?;
    parts.extend(potted(
        v(-0.115, 0.0, -0.03),
        turgor(soil_potential(0.0, 0.0)),
        0.9,
        seed + 1000,
        &mut leaves,
        &mut stalks,
    )?);
    let green = picture([1024, 512], |a, w| {
        let k = f64::from(u8::from(a > 0.5));
        let x = 2.0 * (2.0 * a - k) - 1.0;
        leaf_colour(
            seed + 5 + k as u64,
            [0.035, 0.105, 0.022],
            [0.10, 0.215, 0.045],
            9.0,
            0.30,
            x,
            w,
        )
    })?;
    parts.push(leaves.made(&green, blade_ground(0.30, 1.6e-4, 0.26, 1565)?, false)?);
    parts.push(stalks.round(stuff::glaze([0.20, 0.32, 0.10], 0.38, 1567)?)?);
    Ok(parts.into())
}

pub(super) const WILTED_PLANT: Phenomenon = Phenomenon {
    id: "wilted_plant",
    label: "しおれる鉢植え（左は水をやった鉢）",
    group: Group::Life,
    terms: &["PH-14-062"],
    about: "土が乾くと水を引く力が強くなり、細胞の中の圧力（膨圧）が 0 に近づく。葉柄の硬さを膨圧に比例させ（一割は繊維の分）、葉の重さで曲がる形を棒の式で解く（重さと硬さの比は、水のある鉢の姿に合わせて決めた値）。土の水分と引く力の関係は壌土の代表値（未照合）。葉の形、縁の波、たれた葉が鉢の縁に載る扱いは簡単に決めたもの",
    inputs: &[input("loss", "1 日に失う土の水", "%", 8.5, 1.0, 20.0), SEED],
    duration: Some(14.0 * 86_400.0),
    view: View::new([0.02, 0.33, 0.74], [-0.005, 0.105, 0.0], 32.0, ROOM),
    build: wilted_plant,
};

// ---------------------------------------------------------------- autumn

/// Pigments of a maple leaf `days` after the green stops being renewed: chlorophyll, carotenoids,
/// anthocyanin, over the summer amount of chlorophyll. The same rates as in the lab of `echo-bio`.
///
/// Terms: PH-14-065
fn pigments(days: f64, loss_per_day: f64) -> [f64; 3] {
    let k = loss_per_day;
    [
        (-k * days).exp(),
        0.25 * (-0.25 * k * days).exp(),
        0.8 * (1.0 - (-0.8 * k * (days - 8.0).max(0.0)).exp()),
    ]
}

/// Reflectance (red, green, blue) of a leaf with the pigments (Kubelka & Munk).
fn leaf_reflectance([green, yellow, red]: [f64; 3]) -> [f64; 3] {
    let band = |nm: f64, c: f64, w: f64| (-((nm - c) / w).powi(2)).exp();
    let at = |nm: f64| {
        let k = 0.10
            + green
                * (6.0 * band(nm, 435.0, 35.0)
                    + 2.0 * band(nm, 620.0, 45.0)
                    + 5.0 * band(nm, 675.0, 16.0)
                    + 0.9)
            + yellow * 16.0 * band(nm, 455.0, 38.0)
            + red * 15.0 * band(nm, 528.0, 48.0)
            // Tannins and flavonols of the cell walls take the blue all year (amount unverified).
            + 3.2 * ((440.0 - nm) / 55.0).exp();
        let q = k / 1.2;
        (1.0 + q - (q * q + 2.0 * q).sqrt()) * 0.9
    };
    // Means over the bands of the three basis colours.
    let mean = |a: f64, b: f64| {
        (0..9)
            .map(|i| at(a + (b - a) * f64::from(i) / 8.0))
            .sum::<f64>()
            / 9.0
    };
    [mean(590.0, 660.0), mean(510.0, 580.0), mean(425.0, 490.0)]
}

/// Maple leaf on the plane: distance (over the length of the middle lobe) to the nearest main vein, whether the
/// point belongs to the leaf, and the way along the lobe. The stalk joins at the origin; the middle lobe
/// points to `+y`.
fn maple(x: f64, y: f64, seed: u64) -> (bool, f64, f64) {
    const LOBES: [(f64, f64, f64); 7] = [
        (0.0, 1.0, 0.21),
        (0.80, 0.90, 0.20),
        (-0.80, 0.90, 0.20),
        (1.62, 0.62, 0.17),
        (-1.62, 0.62, 0.17),
        (2.45, 0.30, 0.13),
        (-2.45, 0.30, 0.13),
    ];
    let (mut inside, mut vein, mut along) = (x.hypot(y) < 0.13, f64::MAX, 0.0);
    for (k, (a, long, half)) in LOBES.into_iter().enumerate() {
        let wag = 0.05 * noise(seed, v(k as f64, 0.5, 0.0), 1);
        let (s, c) = (a + wag).sin_cos();
        let (l, t) = ((x * s + y * c) / long, (x * c - y * s) / long);
        if !(0.0..=1.0).contains(&l) {
            continue;
        }
        // Narrow at the foot, widest at 0.55, long tip, with a few large teeth and small ones on them.
        let body = half / long * (0.62 + 0.9 * l).min(1.12) * (1.0 - l).powf(0.62) * 1.35;
        let tooth = |n: f64, h: f64| h * (1.0 - (n * l + 0.13 * t.signum()).fract());
        let edge = body
            * (0.80
                + tooth(4.0, 0.42) * smooth(0.25, 0.5, l)
                + tooth(13.0, 0.13) * smooth(0.15, 0.4, l));
        if t.abs() < edge {
            inside = true;
        }
        // Side veins run into the teeth.
        let rib = (t.abs() / (1.15 - 0.6 * l)).min({
            let q = 7.0 * (l - 0.75 * t.abs() - 0.1);
            let near = (q - q.round()).abs() / 7.0 * 1.6;
            if q > 0.0 && t.abs() < edge {
                near
            } else {
                f64::MAX
            }
        });
        if t.abs() < 1.1 * edge && rib * long < vein {
            vein = rib * long;
            along = l;
        }
    }
    (inside, vein, along)
}

fn autumn_leaves(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xA07);
    let day = cx.time / 86_400.0;
    let loss = cx.get("loss");
    let kinds = 6usize;
    let spread = cx.get("spread");
    // Pictures of six leaves in a row, each with an age of its own.
    let ages: Vec<f64> = (0..kinds)
        .map(|k| (day + spread * (2.0 * (k as f64 + 0.5) / kinds as f64 - 1.0)).max(0.0))
        .collect();
    let table: Vec<[f64; 3]> = (0..=800)
        .map(|i| leaf_reflectance(pigments(f64::from(i) * 0.1, loss)))
        .collect();
    let shade = |age: f64| {
        let q = (10.0 * age).clamp(0.0, 799.9);
        mix(table[q as usize], table[q as usize + 1], q.fract())
    };
    let pictures = image([4096, 1024], |a, w| {
        let q = a * kinds as f64;
        let k = (q as usize).min(kinds - 1);
        // From −1.1 to 1.1 across and −0.45 to 1.05 along.
        let (x, y) = (2.2 * (q - k as f64) - 1.1, 1.5 * w - 0.45);
        let own = seed + 40 * k as u64;
        let (inside, vein, _) = maple(x, y, own);
        // The green goes last beside the veins; sun and shade make patches.
        let near = (-vein / 0.030).exp();
        let patch = noise(own + 1, v(x, y, 0.0) * 2.2, 4);
        let fine = noise(own + 2, v(x, y, 0.0) * 26.0, 3);
        let age = ages[k] * (1.0 - 0.42 * near + 0.75 * patch + 0.12 * fine);
        let mut c = shade(age.max(0.0));
        // Brown spots of dead tissue, more in old leaves.
        let spot = noise(own + 3, v(x, y, 0.0) * 9.0, 3);
        let dead = smooth(0.42, 0.56, spot + 0.004 * ages[k]);
        c = mix(c, [0.10, 0.052, 0.022], 0.85 * dead);
        c = mix(
            c,
            mix(times(c, 1.25), [0.52, 0.40, 0.20], 0.5),
            0.8 * (1.0 - vein / 0.0075).max(0.0),
        );
        [c[0], c[1], c[2], f64::from(u8::from(inside))]
    })?;
    let mut leaves = Sheets::default();
    let mut stalks = Surf::default();
    let count = cx.count("count") as u32;
    // Leaves fall one after the other, more where the wind left some already, and lie on what is there.
    let mut lying: Vec<(f64, f64, f64, f64)> = Vec::new();
    let mut fall = 0u32;
    while lying.len() < count as usize && fall < 40 * count + 40 {
        let i = fall;
        fall += 1;
        let u = |c| rng.uniform_f64(i, 0, c);
        let c = v(0.62 * (u(0) - 0.5), 0.0, 0.42 * (u(1) - 0.55));
        if u(2) > smooth(-0.75, 0.45, noise(seed + 60, c * 9.0, 2)) {
            continue;
        }
        let size = 0.052 * (0.55 + 0.75 * u(3));
        let turn = 2.0 * PI * u(4);
        let (sn, cs) = turn.sin_cos();
        let level = lying
            .iter()
            .filter(|l| (l.0 - c.x).hypot(l.1 - c.z) < 0.62 * (l.2 + size))
            .map(|l| l.3 + 0.0022)
            .fold(0.0012, f64::max);
        lying.push((c.x, c.z, size, level));
        // Drying rolls a leaf about one direction, some much, some hardly, with either side up.
        let dry = (day / 25.0).min(1.2);
        let roll = dry * (0.15 + 1.25 * u(5).powi(2));
        let (rs, rc) = (PI * u(6)).sin_cos();
        let cup = 0.04 + 0.22 * u(7) * dry;
        let tilt = (0.42 * (u(8) - 0.5), 0.42 * (u(9) - 0.5));
        let slim = 0.85 + 0.27 * u(10);
        let side = if u(11) < 0.3 { -1.0 } else { 1.0 };
        let s = seed + 700 + u64::from(i);
        let shape = |x: f64, y: f64| {
            let (x, y) = (slim * side * x, y - 0.3);
            let (p, q) = (x * rc + y * rs, y * rc - x * rs);
            // Bent to an arc of the curvature `roll` across the axis, keeping its length.
            let (bs, bc) = (roll * p).sin_cos();
            let (p, up) = (bs / roll.max(1e-6), (1.0 - bc) / roll.max(1e-6));
            let (x, y) = (p * rc - q * rs, p * rs + q * rc);
            let rise = up + cup * q * q + 0.20 * noise(s, v(x, y, 0.0) * 1.5, 2);
            v(x, rise + tilt.0 * x + tilt.1 * y, y)
        };
        // The lowest place touches what lies below.
        let low = (0..81)
            .map(|k| shape(0.2 * f64::from(k % 9) - 0.8, 0.15 * f64::from(k / 9) - 0.3).y)
            .fold(f64::MAX, f64::min);
        let place = |x: f64, y: f64| {
            let p = shape(x, y);
            c + v(
                size * (p.x * cs + p.z * sn),
                level + size * (p.y - low).max(0.0),
                size * (p.x * sn - p.z * cs),
            )
        };
        let k = (u(12) * kinds as f64) as usize % kinds;
        let part = [k as f64 / kinds as f64, 0.0, 1.0 / kinds as f64, 1.0];
        leaves.add([48, 36], part, |a, w| place(2.2 * a - 1.1, 1.5 * w - 0.45));
        let bow = 0.9 * (u(13) - 0.5);
        let path: Vec<V> = (0..=14)
            .map(|j| {
                let t = f64::from(j) / 14.0;
                place(bow * t * t, -0.62 * t) + UP * 0.0006
            })
            .collect();
        stalks.add(Surf::tube(&path, 7, |j| 0.00062 + 0.00006 * j as f64));
    }
    Ok(vec![
        leaves.made(&pictures, blade_ground(0.42, 1.2e-4, 0.30, 1571)?, true)?,
        stalks.round(stuff::glaze([0.30, 0.10, 0.055], 0.4, 1574)?)?,
    ]
    .into())
}

pub(super) const AUTUMN_LEAVES: Phenomenon = Phenomenon {
    id: "autumn_leaves",
    label: "色づいたカエデの落ち葉",
    group: Group::Life,
    terms: &["PH-14-065"],
    about: "葉緑素の補充が止まると緑が減り、残ったカロテノイドの黄が見え、8 日目から糖でできたアントシアニンの赤が増す。色は三つの色素の吸収とクベルカ・ムンクの式で、色素と渋（タンニン）の吸収の強さは実物の葉の色に近づけて決めた値。葉脈のそばは緑が長く残り、日当たりのむらは乱数。葉の輪郭は決めた形、落ちた場所と向き、乾いて丸まる強さは乱数で、先に落ちた葉の上に載せる。日数は緑の減り始めからで、葉ごとにずれがある",
    inputs: &[
        input("loss", "1 日に減る葉緑素の割合", "1/日", 0.13, 0.01, 0.5),
        input("spread", "葉ごとの日数のずれ", "日", 9.0, 0.0, 20.0),
        input("count", "枚数", "1", 70.0, 1.0, 120.0),
        SEED,
    ],
    duration: Some(32.0 * 86_400.0),
    view: View::new(
        [0.03, 0.42, 0.33],
        [0.0, 0.0, 0.012],
        34.0,
        Light::Day(40.0, 140.0),
    ),
    build: autumn_leaves,
};

// ---------------------------------------------------------------- bubbles

/// Rate at which the plant gives off oxygen, mol/s, for `light` in µmol of photons m⁻² s⁻¹ on leaves of the
/// area `area`, from the rate of photosynthesis of the leaf (Farquhar) at the CO₂ of the water.
///
/// Terms: PH-14-034
fn oxygen(light: f64, area: f64) -> f64 {
    use echo_bio::metabolism::{FarquharParams, net_assimilation};
    use echo_core::units::Quantity;
    let q = |x: f64| Quantity::new(x * 1e-6);
    // Water plants reach a quarter of the rate of a crop leaf: 25 µmol m⁻² s⁻¹ of Rubisco turnover instead of
    // 100 (order of magnitude, unverified). Kinetic constants of Bernacchi et al. 2001, 25 °C.
    let p = FarquharParams {
        v_cmax: q(25.0),
        j_max: q(45.0),
        alpha: 0.24,
        theta: 0.7,
        r_d: q(0.5),
        k_c: Quantity::new(40.5),
        k_o: Quantity::new(27_840.0),
        o_i: Quantity::new(21_000.0),
        gamma_star: Quantity::new(4.28),
    };
    let rate = net_assimilation(Quantity::new(25.0), q(light), &p);
    rate.value().max(0.0) * area
}

/// Rise speed (m/s) of a small bubble of the diameter `d` in water: weight against the drag of Schiller and
/// Naumann, for a face held still by dirt.
fn rise(d: f64) -> f64 {
    let mut w: f64 = 0.05;
    for _ in 0..60 {
        let re = (w * d / 1.0e-6).max(1e-6);
        let cd = 24.0 / re * (1.0 + 0.15 * re.powf(0.687));
        w = 0.5 * w + 0.5 * (4.0 / 3.0 * 9.81 * d / cd).sqrt();
    }
    w
}

fn photosynthesis_bubbles(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0C2);
    let mut green = Sheets::default();
    let mut stems = Surf::default();
    let mut bubbles = Surf::default();
    let shoots = [
        (0.000, 0.012, 0.118, 0.10),
        (-0.003, 0.004, 0.119, -0.02),
        (0.024, 0.008, 0.1155, 0.03),
        (-0.034, -0.012, 0.150, -0.12),
        (0.036, -0.045, 0.185, 0.05),
        (-0.062, -0.040, 0.170, 0.10),
        (0.068, -0.048, 0.165, -0.10),
        (-0.018, -0.060, 0.200, -0.05),
        (0.100, -0.075, 0.180, 0.10),
        (-0.100, -0.075, 0.190, 0.02),
        (-0.045, -0.095, 0.210, 0.12),
        (0.040, -0.100, 0.220, -0.06),
        (0.005, -0.110, 0.230, 0.09),
        (-0.080, -0.115, 0.215, -0.04),
        (0.078, -0.115, 0.225, 0.03),
        (0.120, -0.105, 0.200, -0.10),
    ];
    let long = 0.017;
    let mut tops = Vec::new();
    for (k, (x, z, high, lean)) in shoots.into_iter().enumerate() {
        let s = seed + 20 * k as u64;
        let n = 60;
        let at = |t: f64| {
            v(
                x + lean * high * t * t + 0.004 * noise(s, v(3.0 * t, 0.0, 0.0), 2) * t,
                high * t,
                z + 0.005 * noise(s + 1, v(3.0 * t, 0.0, 0.0), 2) * t,
            )
        };
        let path: Vec<V> = (0..=n).map(|i| at(f64::from(i) / f64::from(n))).collect();
        stems.add(Surf::tube(&path, 9, |_| 0.0012));
        tops.push(path[n as usize]);
        // Whorls of four small leaves, closer together at the tip.
        let mut t: f64 = 0.10;
        let mut j = 0u32;
        while t < 1.0 {
            let foot = at(t);
            let axis = (at((t + 0.01).min(1.0)) - at(t - 0.01)).normalized();
            let e = crate::shapes::perpendicular(axis);
            let f = axis.cross(e);
            let young = smooth(0.80, 1.0, t);
            for i in 0..5u32 {
                let u = |c| rng.uniform_f64(j * 8 + i, 1 + k as u32, c);
                let a =
                    2.0 * PI * (f64::from(i) / 5.0 + 0.1 * f64::from(j % 2)) + 0.3 * (u(0) - 0.5);
                let out = e * a.cos() + f * a.sin();
                let dir = (out + axis * (0.35 + 1.6 * young + 0.25 * (u(1) - 0.5))).normalized();
                let leaf = Lamina {
                    base: foot + out * 0.001,
                    dir,
                    up: (axis - dir * axis.dot(dir)).normalized(),
                    long: long * (1.0 - 0.45 * young) * (0.85 + 0.3 * u(2)),
                    half: 0.0016,
                    bend: 0.9 + 0.5 * u(3) - 1.4 * young,
                    fold: 0.18,
                    wave: 0.0006,
                    seed: s + u64::from(j * 8 + i),
                };
                green.add([4, 12], ALL, |x, w| {
                    leaf.at(x, w, |w| {
                        (1.0 - w.powi(3)).max(0.0) * (0.7 + 0.6 * w).min(1.0)
                    })
                });
                // Small bubbles sit on the leaves where gas comes out.
                for b in 0..4u32 {
                    let q = |c| u(20 + 5 * b + c);
                    if q(0) > 0.28 * cx.get("light").min(1000.0) / 400.0 {
                        continue;
                    }
                    let p = leaf.at(0.5 + 0.7 * (q(1) - 0.5), 0.15 + 0.75 * q(2), |_| 1.0);
                    let r = 0.00012 + 0.00036 * q(3).powi(3);
                    bubbles.add(ball(p + UP * (0.92 * r), v(r, r, r), 6));
                }
            }
            t += (0.0050 - 0.0034 * young) / high;
            j += 1;
        }
    }
    // Streams from the cut ends: the gas of the whole shoot leaves there.
    let area = 0.006;
    let rate = oxygen(cx.get("light"), area);
    let gas = rate * 8.314 * 298.15 / 101_325.0;
    let d = 1.0e-3 * cx.get("bubble");
    let each = gas / (PI / 6.0 * d.powi(3));
    let w = rise(d);
    for (k, top) in tops.iter().enumerate() {
        let gap = 1.0 / each.max(1e-9);
        let offset = rng.uniform_f64(k as u32, 90, 0);
        let first = (cx.time / gap + offset).fract() * gap;
        for i in 0..400u32 {
            let y = (first + f64::from(i) * gap) * w;
            if y > 0.30 || cx.time < first + f64::from(i) * gap - gap {
                break;
            }
            let id = (cx.time / gap + offset).floor() as i64 - i64::from(i);
            let u = |c| rng.uniform_f64((id + 100_000) as u32, 91 + k as u32, c);
            let s = 0.9 + 0.2 * u(0);
            // They wobble a little on the way.
            let q = *top
                + v(
                    0.0022 * (y * 160.0 + 6.0 * u(1)).sin() * (y / 0.03).min(1.0),
                    y + 0.6 * d,
                    0.0022 * (y * 140.0 + 6.0 * u(2)).cos() * (y / 0.03).min(1.0),
                );
            bubbles.add(ball(q, v(0.52, 0.47, 0.52) * (d * s), 14));
        }
    }
    let leaf = picture([64, 256], |a, w| {
        let x = 2.0 * a - 1.0;
        let c = mix(
            [0.055, 0.19, 0.025],
            [0.15, 0.36, 0.05],
            0.5 + 0.8 * noise(seed + 3, v(x * 2.0, w * 5.0, 0.0), 3),
        );
        mix(c, [0.24, 0.42, 0.10], 0.6 * (-(x / 0.12).powi(2)).exp())
    })?;
    let mut parts = vec![
        green.made(&leaf, blade_ground(0.35, 5e-5, 0.45, 1581)?, false)?,
        stems.round(stuff::glaze([0.18, 0.33, 0.07], 0.35, 1584)?)?,
    ];
    if !bubbles.t.is_empty() {
        // Gas inside, water outside: beyond 48.6° the face is a perfect mirror.
        parts.push(bubbles.round(super::tools::gas_in_water()?)?);
    }
    // Gravel on the floor of the tank and a dark back wall with algae.
    let mut stones = Surf::default();
    for i in 0..2600u32 {
        let u = |c| rng.uniform_f64(i, 80, c);
        let (x, z) = (0.34 * (u(0) - 0.5), 0.075 - 0.20 * u(1));
        let r = 0.0016 + 0.0024 * u(2).powi(2);
        let mut b = ball(v(0.0, 0.0, 0.0), v(r, 0.7 * r, r * (0.7 + 0.3 * u(3))), 6);
        let a = 2.0 * PI * u(4);
        b.map(|p| {
            super::tools::spun(
                p * (1.0 + 0.25 * noise(u64::from(i), p * (0.8 / r), 2)),
                a,
                v(x, 0.4 * r - 0.003 * u(5), z),
            )
        });
        stones.add(b);
    }
    parts.push(stones.round(stuff::stone("rock_limestone", 1586)?)?);
    parts.push(
        Surf::grid(1, 1, false, |a, b| {
            v(0.6 * (2.0 * a - 1.0), -0.002, 0.3 - 0.45 * b)
        })
        .with(stuff::gravel_bed(0.004, 1588)?)?,
    );
    parts.push(sheet(
        [8, 8],
        |a, b| v(0.16 * (2.0 * a - 1.0), 0.28 * b - 0.01, -0.145),
        [512, 512],
        |a, b| {
            let n = noise(seed + 8, v(a * 14.0, b * 14.0, 0.0), 5);
            mix(
                [0.004, 0.014, 0.012],
                [0.022, 0.060, 0.030],
                0.4 + 0.9 * n + 0.5 * (b - 0.3),
            )
        },
        super::tools::ground(
            0.1,
            0.02,
            1.0,
            echo_light::integrator::extended::grain::Grain::even(0.8),
            Vec::new(),
            1590,
        )
        .made()?,
    )?);
    Ok(parts.into())
}

pub(super) const PHOTOSYNTHESIS_BUBBLES: Phenomenon = Phenomenon {
    id: "photosynthesis_bubbles",
    label: "光を浴びた水草の酸素の泡",
    group: Group::Life,
    terms: &["PH-14-034"],
    about: "水の中のカメラで茎の先に寄り、斜め後ろから日が差す。光の強さから光合成の速さ（ファーカーのモデル、係数は水草の桁の代表値で未照合）を求め、茎の先の切り口から出る酸素の泡の数を決める。泡は重さと抵抗の釣り合う速さで昇り、水から気体への全反射で銀色に光る。泡の直径は入力、ゆれの形と葉に付く小さい泡の場所は決めた形と乱数。水の色と水面は入れない",
    inputs: &[
        input(
            "light",
            "光の強さ（光合成有効光）",
            "µmol/m²/s",
            800.0,
            0.0,
            2000.0,
        ),
        input("bubble", "泡の直径", "mm", 0.6, 0.3, 3.0),
        SEED,
    ],
    duration: Some(20.0),
    view: View::new(
        [0.016, 0.128, 0.090],
        [0.0155, 0.1265, 0.0],
        13.5,
        Light::Bare(35.0, 330.0),
    ),
    build: photosynthesis_bubbles,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bimetal_strip_bends_like_a_tepal() {
        // Faces of the lengths L(1 ± e/2) at the distance h enclose the angle e L / h.
        let e = inner_growth(1e7, 25.0);
        let (l, h) = TEPAL;
        let radius = h / e;
        assert!((opening(e) - l / radius).abs() < 1e-12);
        // Fully open: about 53°; cold air closes the flower.
        assert!((45.0..62.0).contains(&opening(e).to_degrees()));
        assert!(inner_growth(1e7, 12.0) < 0.0);
    }

    #[test]
    fn beans_sprout_after_sixty_degree_days() {
        assert!(stage(59.0).root == 0.0 && stage(65.0).root > 0.004);
        // 14 K above the base: 60 / 14 = 4.3 days.
        assert!((SPROUT / heat_sum(1.0, 22.0, 8.0) - 4.29).abs() < 0.01);
    }

    #[test]
    fn open_pores_lose_a_few_millimoles() {
        // Well-watered leaves lose 2 to 6 mmol m⁻² s⁻¹ in air of 50 % humidity (gas exchange, textbook).
        let e = water_loss(pore_width(20.0), 0.5) * 1e3;
        assert!((2.0..7.5).contains(&e), "{e}");
        assert_eq!(water_loss(pore_width(3.0), 0.5), 0.0);
        assert!(water_loss(5e-6, 1.0).abs() < 1e-12);
    }

    #[test]
    fn stalks_sag_like_a_beam() {
        // Small load on a level stalk: the end turns by W L² / (2 E I).
        let a = sag(0.01, 0.5 * PI, 400);
        assert!(
            ((a[399] - 0.5 * PI) / 0.005 - 1.0).abs() < 0.02,
            "{}",
            a[399]
        );
        assert!(turgor(-0.01) > 0.5 && turgor(-0.8) == 0.0);
    }

    #[test]
    fn leaves_turn_from_green_to_red() {
        let (a, b) = (
            leaf_reflectance(pigments(0.0, 0.13)),
            leaf_reflectance(pigments(30.0, 0.13)),
        );
        assert!(a[1] > a[0] && b[0] > 2.0 * b[1], "{a:?} {b:?}");
    }

    #[test]
    fn a_shoot_gives_some_bubbles_a_second() {
        // Millimetre bubbles rise with 0.11 m/s (Clift, Grace & Weber 1978, dirty water).
        assert!((rise(1e-3) - 0.11).abs() < 0.015, "{}", rise(1e-3));
        // Stokes for the small: g d² / 18 ν.
        assert!((rise(4e-5) / (9.81 * 1.6e-9 / 18e-6) - 1.0).abs() < 0.05);
        assert!(oxygen(0.0, 1.0) == 0.0 && oxygen(800.0, 1.0) > 3e-6);
    }

    #[test]
    fn joints_lose_their_pressure() {
        // 0.5 osmol/l at 25 °C presses with 1.24 MPa.
        assert!((joint(-1.0, 1.0) - (1.2394 - 0.2)).abs() < 0.002);
        assert_eq!(folded(-0.1, 1.0, 1.0), 0.0);
        assert!(folded(0.5, 0.8, 1.0) < 1.0 && folded(5.0, 0.8, 1.0) == 1.0);
    }
}
