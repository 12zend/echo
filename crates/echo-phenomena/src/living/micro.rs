//! Cells in the eyepiece of a microscope: blood, onion skin, a dividing cell, a slipper animalcule.
//!
//! The image is computed point by point from the thickness of dyes (Beer and Lambert), from the light of dyes
//! that glow, or from the light that small things scatter, blurred to the resolution of the lens and set
//! where the eyepiece shows it, 20 mm wide.
//!
//! Terms: PH-14-033, PH-14-009, PH-14-024, PH-14-046

use std::f64::consts::PI;
use std::sync::Arc;

use echo_bio::membranes::{osmotic_flux, van_t_hoff_pressure};
use echo_bio::metabolism::hill_saturation;
use echo_core::rng::Rng;
use echo_core::units::{Pressure, Quantity, Temperature};
use echo_light::integrator::texture::{Image, Placement, SpectralMap, Wrap};
use echo_light::integrator::{Material, Primitive};
use rayon::prelude::*;

use super::tools::{SEED, basis, bell, mix, smooth, times};
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb};

/// Radius of the image in the eyepiece, m, and the height of its middle.
const FIELD: f64 = 0.010;
const UP: f64 = 0.012;
/// Pixels along a side of the image.
const N: usize = 1400;
const VIEW: View = View::new([0.0, UP, 0.12], [0.0, UP, 0.0], 8.3, Light::Void);

/// Light in the field, red, green and blue.
struct Plate {
    p: Vec<[f32; 3]>,
    /// Half width of the field, µm.
    half: f64,
}

impl Plate {
    /// Field filled point by point; places in µm from the middle, `y` up.
    fn filled(half: f64, f: impl Fn(f64, f64) -> [f64; 3] + Sync) -> Self {
        let at = |i: usize| ((i as f64 + 0.5) / N as f64 * 2.0 - 1.0) * half;
        let p = (0..N * N)
            .into_par_iter()
            .map(|i| f(at(i % N), at(i / N)).map(|x| x as f32))
            .collect();
        Self { p, half }
    }

    /// Adds a soft spot of the width `s` (µm).
    fn dot(&mut self, x: f64, y: f64, s: f64, c: [f64; 3]) {
        let k = 0.5 * N as f64 / self.half;
        let (x, y, s) = (
            x * k + 0.5 * N as f64,
            y * k + 0.5 * N as f64,
            (s * k).max(0.6),
        );
        let r = 2.6 * s;
        let lo = |a: f64| (a - r).max(0.0) as usize;
        let hi = |a: f64| ((a + r).max(-1.0) + 1.0).min(N as f64) as usize;
        for j in lo(y)..hi(y) {
            for i in lo(x)..hi(x) {
                let d = (i as f64 + 0.5 - x).powi(2) + (j as f64 + 0.5 - y).powi(2);
                let w = (-0.5 * d / (s * s)).exp();
                let q = &mut self.p[j * N + i];
                (0..3).for_each(|m| q[m] += (c[m] * w) as f32);
            }
        }
    }

    /// Adds a thread through the points.
    fn thread(&mut self, path: &[[f64; 2]], s: f64, c: [f64; 3]) {
        for w in path.windows(2) {
            let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            let n = (d / (0.8 * s)).ceil().max(1.0);
            for i in 0..n as usize {
                let t = (i as f64 + 0.5) / n;
                let at = |k: usize| w[0][k] + (w[1][k] - w[0][k]) * t;
                self.dot(at(0), at(1), s, c.map(|x| x * d / (n * s)));
            }
        }
    }

    /// Blur of the width `s` (µm) in both directions.
    fn blur(&mut self, s: f64) {
        let s = s * 0.5 * N as f64 / self.half;
        let r = (3.0 * s).ceil() as isize;
        let kernel: Vec<f32> = (-r..=r)
            .map(|i| (-0.5 * (i as f64 / s).powi(2)).exp() as f32)
            .collect();
        let all: f32 = kernel.iter().sum();
        for _ in 0..2 {
            // Along the rows, and turned over for the next round.
            let old = std::mem::take(&mut self.p);
            self.p = (0..N * N)
                .into_par_iter()
                .map(|q| {
                    let (i, j) = (q / N, q % N);
                    let mut sum = [0f32; 3];
                    for (k, w) in kernel.iter().enumerate() {
                        let x = (i as isize + k as isize - r).clamp(0, N as isize - 1) as usize;
                        let c = old[j * N + x];
                        (0..3).for_each(|m| sum[m] += c[m] * w);
                    }
                    sum.map(|x| x / all)
                })
                .collect();
        }
    }

    /// The image behind the field stop.
    fn shown(self, level: f64) -> Result<Parts, String> {
        let top = self
            .p
            .par_iter()
            .map(|c| c[0].max(c[1]).max(c[2]))
            .reduce(|| 1e-6, f32::max);
        let texels = self
            .p
            .par_iter()
            .enumerate()
            .map(|(q, c)| {
                let at = |i: usize| (i as f64 + 0.5) / N as f64 * 2.0 - 1.0;
                let r = at(q % N).hypot(at(q / N));
                // The lamp is a little weaker at the edge, which the stop cuts sharply.
                let w = (smooth(1.0, 0.993, r) * (1.0 - 0.16 * r * r)) as f32 / top;
                [c[0] * w, c[1] * w, c[2] * w, 1.0]
            })
            .collect();
        let image = Arc::new(Image::new(N, N, texels).ok_or("image")?);
        let s = Surf::grid(1, 1, false, |a, b| {
            v(FIELD * (2.0 * a - 1.0), UP + FIELD * (2.0 * b - 1.0), 0.0)
        });
        let uvs =
            s.t.iter()
                .map(|t| t.map(|i| [(i % 2) as f32, (i / 2) as f32]))
                .collect();
        let map = SpectralMap {
            placement: Placement {
                image,
                uvs: Arc::new(uvs),
                transform: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                wrap: [Wrap::Clamp; 2],
            },
            basis: basis(),
        };
        let lamp = rgb::sampled(|l| level * f64::from(top) * rgb::d65(l) * 1.6e6);
        let m = Material::lambertian(crate::flat(0.0))
            .with_emission_spectrum(lamp)
            .with_emission_map(map);
        Ok(vec![Primitive::new(s.mesh(false)?, m)].into())
    }
}

/// Light that is left behind the absorbances `a` (natural logarithm).
fn through(a: [f64; 3]) -> [f64; 3] {
    a.map(|a| (-a).exp())
}

// ---------------------------------------------------------------- blood

/// Thickness (µm) of a red cell at the distance `r` (µm) from its middle (Evans & Fung 1972, Microvasc. Res.
/// 4, 335; coefficients for 300 mosmol as usually quoted, unverified).
fn red_cell(r: f64) -> f64 {
    let q = (r / 3.91).powi(2);
    if q >= 1.0 {
        return 0.0;
    }
    (1.0 - q).sqrt() * (0.81 + 7.83 * q - 4.39 * q * q)
}

/// Absorbance (ln) of haemoglobin for 1 µm of a red cell, red, green and blue, at the saturation `s`: 20 mmol/l
/// of haem; extinctions 0.3 and 1.6, 10.5 and 12.5, 9 and 5 /(mmol/l cm) with and without oxygen (rounded from
/// the table of Prahl as recalled; unverified).
///
/// Terms: PH-14-033
fn haemoglobin(s: f64) -> [f64; 3] {
    [[0.3, 1.6], [10.5, 12.5], [9.0, 5.0]]
        .map(|[oxy, deoxy]| std::f64::consts::LN_10 * 20.0 * 1e-4 * (oxy * s + deoxy * (1.0 - s)))
}

/// A cell on the slide.
struct Cell {
    x: f64,
    y: f64,
    size: f64,
    /// Stretch and its direction.
    oval: (f64, f64),
    /// 0 red, 1 neutrophil, 2 lymphocyte, 3 platelet.
    kind: u32,
    id: u64,
}

impl Cell {
    /// Place in the cell, µm of a round cell of the usual size.
    fn inside(&self, x: f64, y: f64) -> (f64, f64) {
        let (dx, dy) = (x - self.x, y - self.y);
        let (s, c) = self.oval.1.sin_cos();
        let (a, b) = (dx * c + dy * s, dy * c - dx * s);
        (a / self.size / self.oval.0, b / self.size * self.oval.0)
    }
}

fn blood_smear(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xB100D);
    let half = 0.5 * cx.get("width");
    let mut cells: Vec<Cell> = Vec::new();
    let white = [(-0.36, 0.22, 1), (0.44, -0.36, 2), (0.30, 0.62, 1)];
    for (k, (x, y, kind)) in white.into_iter().enumerate() {
        cells.push(Cell {
            x: x * 38.0,
            y: y * 38.0,
            size: 1.0,
            oval: (1.03, 0.4 + k as f64),
            kind,
            id: 900 + k as u64,
        });
    }
    let wide = 1.1 * half;
    let share = cx.get("haematocrit");
    let count = (share * 4.0 * wide * wide / 48.0) as usize;
    for i in 0..60_000u32 {
        let u = |c| rng.uniform_f64(i, 0, c);
        if cells.len() >= count + 3 {
            break;
        }
        let kind = if u(5) < 0.07 { 3 } else { 0 };
        let (x, y) = (wide * (2.0 * u(0) - 1.0), wide * (2.0 * u(1) - 1.0));
        let r = |k: u32| [3.9, 6.8, 5.0, 1.5][k as usize];
        // A few cells lie over each other.
        let give = if u(6) < 0.10 { 0.72 } else { 1.0 };
        if cells
            .iter()
            .all(|c| (c.x - x).hypot(c.y - y) > give * (r(c.kind) + r(kind)))
        {
            cells.push(Cell {
                x,
                y,
                size: 1.0 + 0.10 * (u(2) - 0.5),
                oval: (1.0 + 0.09 * u(3).powi(2), PI * u(4)),
                kind,
                id: u64::from(i),
            });
        }
    }
    let p50 = 3.57e3 * cx.si("bio.metabolism.hb_p50_scale")?;
    let oxygen = Pressure::new(cx.get("oxygen") * 1e3);
    let blood = haemoglobin(hill_saturation(oxygen, Pressure::new(p50), 2.7));
    let stain = cx.get("stain");
    let mut plate = Plate::filled(half, |x, y| {
        // Traces of stain on the glass.
        let film = 0.022 * (1.0 + noise(seed + 1, v(x, y, 0.0) * 0.05, 3)) * stain;
        let mut a = [0.4 * film, film, 0.5 * film];
        for c in &cells {
            if (c.x - x).hypot(c.y - y) > 9.0 {
                continue;
            }
            let (p, q) = c.inside(x, y);
            let edge = 1.0 + 0.030 * noise(c.id, v(p, q, 0.0) * (0.8 / p.hypot(q).max(0.5)), 2);
            let r = p.hypot(q) / edge;
            let grain = |f: f64| noise(c.id + 7, v(p, q, 0.0) * f, 3);
            let mut add = |k: [f64; 3], d: f64| (0..3).for_each(|m| a[m] += k[m] * d);
            match c.kind {
                0 => {
                    let t = red_cell(r);
                    add(blood, t);
                    // Eosin binds to haemoglobin and takes the green.
                    add([0.012, 0.235, 0.135], stain * t * (1.0 + 0.05 * grain(0.7)));
                    // The rim bends light out of the lens.
                    add([0.16; 3], bell(r, 3.90, 0.16));
                }
                1 => {
                    let body = smooth(6.4, 5.9, r);
                    add([0.10, 0.20, 0.09], stain * body * (1.0 + 0.7 * grain(2.6)));
                    // Nucleus of three or four lobes on threads.
                    let mut n = 0.0f64;
                    for k in 0..4u32 {
                        let t = -1.9 + 1.25 * f64::from(k);
                        let (lx, ly) = (2.9 * t.cos() - 0.4, 2.9 * t.sin());
                        let w = 1.75 + 0.35 * noise(c.id, v(f64::from(k), 0.0, 0.0), 1);
                        n = n.max(smooth(w + 0.25, w - 0.25, (p - lx).hypot(q - ly)));
                    }
                    let ring =
                        bell(p.hypot(q), 2.85, 0.42) * f64::from(u8::from(q.atan2(p + 0.4) > -1.9));
                    n = n.max(0.8 * ring);
                    add([1.05, 1.75, 0.62], stain * n * (0.85 + 0.45 * grain(1.3)));
                    add([0.05; 3], body + n);
                }
                2 => {
                    let body = smooth(4.7, 4.3, r);
                    let n = smooth(4.0, 3.6, (p + 0.35).hypot(q));
                    add([0.42, 0.34, 0.10], stain * body * (1.0 + 0.3 * grain(1.2)));
                    add([1.15, 1.70, 0.60], stain * n * (0.85 + 0.40 * grain(0.9)));
                    add([0.05; 3], body + n);
                }
                _ => {
                    let body = smooth(1.45, 0.9, r * (1.0 + 0.25 * grain(0.7)));
                    add(
                        [0.30, 0.55, 0.16],
                        (stain + 0.1) * body * (1.0 + 1.1 * grain(2.2)).max(0.2),
                    );
                }
            }
        }
        let c = through(a);
        [c[0], 0.985 * c[1], 0.955 * c[2]]
    });
    // An immersion lens resolves about 0.25 µm.
    plate.blur(0.11);
    plate.shown(1.0)
}

pub(super) const BLOOD_SMEAR: Phenomenon = Phenomenon {
    id: "blood_smear",
    label: "血液の塗抹標本（顕微鏡）",
    group: Group::Life,
    terms: &["PH-14-033"],
    about: "油浸の対物レンズで見た像を、接眼レンズの視野（直径 20 mm）の大きさで置く。赤血球は測定された厚さの式（中央がくぼむ）で、色はヘモグロビンとエオシンの吸収を厚さに掛けたもの。酸素の圧力から結合の割合をヒルの式で求め、吸収を変えるが、2 µm の厚さでは目に見える差は小さい。染めない標本（染色 0）は淡い麦わら色。白血球と血小板の形、並びは決めた形と乱数",
    inputs: &[
        input("width", "視野の幅", "µm", 78.0, 20.0, 200.0),
        input("haematocrit", "血球の詰まり方", "1", 0.62, 0.05, 0.75),
        input("oxygen", "酸素の圧力", "kPa", 13.3, 0.0, 20.0),
        input("stain", "染色の濃さ", "1", 1.0, 0.0, 2.0),
        SEED,
    ],
    duration: None,
    view: VIEW,
    build: blood_smear,
};

// ---------------------------------------------------------------- onion

/// Volume of the living part of an onion cell over its start, `seconds` after the change to a sugar solution of
/// `outside` mol/m³. Its sap has 350 mol/m³; a tenth of the volume does not move.
///
/// Terms: PH-14-009, PH-14-005
fn protoplast(outside: f64, seconds: f64, speed: f64) -> f64 {
    let warm = Temperature::new(298.15);
    let push = |c: f64| van_t_hoff_pressure(Quantity::new(c), 1.0, warm);
    let (sap, still) = (350.0, 0.10);
    // Conductance 2·10⁻¹³ m/(s Pa) (order of magnitude for plant cells, unverified), 0.055 µm⁻¹ of face.
    let conductance = 2.0e-13 * speed;
    let face = 0.055e6;
    let mut x = 1.0;
    let n = seconds.max(200.0).ceil();
    let dt = seconds / n;
    for _ in 0..n as usize {
        let inside = sap * (1.0 - still) / (x - still);
        let pull = push(inside) - push(outside);
        // The wall holds a swollen cell.
        let wall = Pressure::new(if x > 1.0 { 40.0e6 * (x - 1.0) } else { 0.0 });
        let j = osmotic_flux(Quantity::new(conductance), 1.0, pull, wall).value();
        x = (x + j * face * dt).clamp(0.2, 1.1);
    }
    x
}

fn osmosis_cells(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x0510);
    let half = 0.5 * cx.get("width");
    let outside = 1000.0 * cx.get("sugar");
    // Rows of long cells, turned a little against the field.
    let (high, long) = (62.0, 235.0);
    let turn: f64 = 0.16;
    let table: Vec<f64> = (0..=60)
        .map(|i| protoplast(outside, cx.time, 0.4 + 1.6 * f64::from(i) / 60.0))
        .collect();
    let row = |y: f64, x: f64, j: i64| {
        let bend = |j: i64| {
            j as f64 * high
                + 9.0 * noise(seed + 3, v(x / 190.0, j as f64 * 3.7, 0.0), 2)
                + 5.0 * noise(seed + 4, v(0.0, j as f64 * 1.3, 0.0), 1)
        };
        (y - bend(j), bend(j + 1) - y)
    };
    let end = |j: i64, i: i64, y: f64| {
        let u = |c: u32| rng.uniform_f64((j + 60) as u32, (i + 60) as u32, c);
        (i as f64 + 0.62 * u(0) + 0.5 * (j.rem_euclid(2)) as f64) * long + (u(1) - 0.5) * 1.1 * y
    };
    let mut plate = Plate::filled(half, |x0, y0| {
        let (s, c) = turn.sin_cos();
        let (x, y) = (x0 * c + y0 * s, y0 * c - x0 * s);
        let j0 = (y / high).floor() as i64;
        let j = (j0 - 1..=j0 + 1)
            .find(|&j| {
                let (a, b) = row(y, x, j);
                a >= 0.0 && b > 0.0
            })
            .unwrap_or(j0);
        let (a, b) = row(y, x, j);
        let i0 = (x / long).floor() as i64;
        let i = (i0 - 2..=i0 + 1)
            .find(|&i| end(j, i, a - 0.5 * high) <= x && x < end(j, i + 1, a - 0.5 * high))
            .unwrap_or(i0);
        let (l, r) = (
            x - end(j, i, a - 0.5 * high),
            end(j, i + 1, a - 0.5 * high) - x,
        );
        let u = |c: u32| rng.uniform_f64((j + 60) as u32, (i + 60) as u32, 10 + c);
        let wall = a.min(b).min(l).min(r);
        // Middle lamella dark, walls bright beside it.
        let mut dim = [0.0; 3];
        let lines = 0.62 * bell(wall, 0.0, 1.3) + 0.16 * bell(wall, 4.6, 0.9);
        dim.iter_mut().for_each(|d| *d += lines);
        let glow = 1.0 + 0.16 * bell(wall, 2.6, 1.2);
        // The living part keeps a round outline while it pulls back: first from the ends and corners.
        let left = {
            let q = 60.0 * u(0);
            table[q as usize] + (table[(q as usize + 1).min(60)] - table[q as usize]) * q.fract()
        };
        let (w, h) = (0.5 * (l + r), 0.5 * (a + b));
        let gone = (1.0 - left).max(0.0);
        let side = 0.30 * gone * h;
        let area = |ends: f64| {
            let (p, q) = (w - ends - 2.5, h - side - 2.5);
            let round = q * smooth(0.0, 0.25, gone).max(0.10);
            4.0 * p * q - (4.0 - PI) * round * round
        };
        let full = area(0.0) / (1.0 - 0.30 * gone).max(0.1);
        let (mut lo, mut hi) = (0.0, w);
        for _ in 0..18 {
            let mid = 0.5 * (lo + hi);
            if area(mid) > left * full * (1.0 - 0.10 * gone) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let (p, q) = ((w - lo - 2.5).max(1.0), h - side - 2.5);
        let round = q * smooth(0.0, 0.25, gone).max(0.10);
        let shift = (w - p) * 0.8 * (u(1) - 0.5);
        let (dx, dy) = ((0.5 * (r - l) + shift).abs(), (0.5 * (b - a)).abs());
        let (ex, ey) = (dx - (p - round), dy - (q - round));
        let wobble = 1.6 * gone * noise(seed + 9, v(x, y, 0.0) * 0.06, 2);
        let d = round - ex.max(0.0).hypot(ey.max(0.0)) - ex.max(ey).min(0.0) + wobble;
        // Red dye of the vacuole; the same amount in less room is darker.
        let dye = if u(2) < 0.10 {
            0.10
        } else {
            0.55 + 0.75 * u(3)
        } / left;
        let inside = smooth(-0.5, 1.4, d);
        let depth = dye
            * inside
            * (0.55 + 0.45 * smooth(0.0, 15.0, d))
            * (1.0 + 0.06 * noise(seed + 10, v(x, y, 0.0) * 0.05, 3));
        let k = [0.20, 1.15, 0.50];
        (0..3).for_each(|m| {
            dim[m] += k[m] * depth + 0.38 * bell(d, 0.0, 0.9) * f64::from(u8::from(gone > 0.03))
        });
        // Pale nucleus pressed to the membrane.
        let nx = 0.55 * p * (2.0 * u(4) - 1.0);
        let n = ((r - l) * 0.5 + shift - nx).hypot(((b - a) * 0.5 - 0.45 * q) * 1.25);
        let nucleus = smooth(10.0, 8.6, n) * inside;
        (0..3).for_each(|m| {
            dim[m] += nucleus * ([0.10, 0.02, 0.10][m] - 0.35 * k[m] * depth)
                + 0.18 * bell(n, 9.3, 0.8) * inside
        });
        // Dust and cell sap grains.
        let speck = noise(seed + 11, v(x, y, 0.0) * 0.55, 2);
        dim.iter_mut()
            .for_each(|d| *d += 0.5 * smooth(0.62, 0.78, speck) + 0.02 * speck);
        let light = through(dim);
        [
            glow * light[0],
            0.985 * glow * light[1],
            0.94 * glow * light[2],
        ]
    });
    plate.blur(0.8);
    plate.shown(1.0)
}

pub(super) const OSMOSIS_CELLS: Phenomenon = Phenomenon {
    id: "osmosis_cells",
    label: "しぼむ赤タマネギの細胞（顕微鏡）",
    group: Group::Life,
    terms: &["PH-14-009", "PH-14-005"],
    about: "赤タマネギの皮に濃い砂糖水を垂らして顕微鏡で見る像を、接眼レンズの視野の大きさで置く。内と外の浸透圧の差で膜から水が出て、色のついた中身が細胞の壁から離れて縮み、同じ量の色素が濃く見える。体積は水の流れの式を時間で積分し、落ち着く先は圧力が釣り合う体積（ボイル・ファントホッフ）。縮んだ輪郭は面積の合う丸い角の形、壁の並びと膜の通しやすさの差は乱数",
    inputs: &[
        input("sugar", "砂糖水の濃さ", "mol/L", 0.70, 0.0, 1.5),
        input("width", "視野の幅", "µm", 560.0, 100.0, 1500.0),
        SEED,
    ],
    duration: Some(900.0),
    view: VIEW,
    build: osmosis_cells,
};

// ---------------------------------------------------------------- division

/// Course of a division (minutes from its start): order of the plate, way of the chromosomes from the middle
/// to the poles, distance between the poles (µm), depth of the furrow.
///
/// Terms: PH-14-024
#[derive(Debug, Clone, Copy)]
struct Mitosis {
    plate: f64,
    apart: f64,
    poles: f64,
    furrow: f64,
    loose: f64,
}

fn mitosis(min: f64) -> Mitosis {
    // The chromosomes go at 1.5 µm/min towards the poles while these part by 1 µm/min.
    let split = (min - 27.0).max(0.0);
    let poles = 11.0 + (1.0 * split).min(9.0);
    Mitosis {
        plate: smooth(2.0, 20.0, min),
        apart: (2.0 * split).min(0.5 * poles - 1.2),
        poles,
        furrow: smooth(31.5, 42.0, min),
        loose: smooth(40.0, 58.0, min),
    }
}

/// Radius of the two halves and the distance of their middles from the furrow while the volume of a ball of the
/// radius `r` stays the same.
fn halves(r: f64, furrow: f64) -> (f64, f64) {
    // Two balls that overlap: `V = 2 (4/3 π a³ − cap)`, the middles apart by 2 d.
    let d = 0.98 * r * furrow / 2f64.cbrt() + 0.18 * r * furrow.min(0.2) * 5.0 * (1.0 - furrow);
    let volume = |a: f64| {
        let h = (a - d).max(0.0);
        2.0 * (4.0 / 3.0 * PI * a.powi(3) - PI * h * h * (3.0 * a - h) / 3.0)
    };
    let (mut lo, mut hi) = (0.5 * r, 1.1 * r);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if volume(mid) < 4.0 / 3.0 * PI * r.powi(3) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, d)
}

fn cell_division(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x00D1);
    let half = 0.5 * cx.get("width");
    let min = cx.time / 60.0;
    let m = mitosis(min);
    // Cells around the dividing one, spread flat on the glass.
    let others: [(f64, f64, f64, f64); 6] = [
        (-24.0, 12.0, 11.0, 0.5),
        (21.0, 19.0, 11.5, 2.2),
        (26.0, -10.0, 10.5, 1.2),
        (-20.0, -18.0, 11.5, 2.8),
        (3.0, -29.0, 11.0, 0.1),
        (-4.0, 31.0, 10.0, 1.7),
    ];
    let green = [0.05, 1.0, 0.16];
    let blue = [0.10, 0.26, 1.0];
    let turn: f64 = 0.35;
    let (sn, cs) = turn.sin_cos();
    let place = |x: f64, y: f64| [x * cs - y * sn, x * sn + y * cs];
    let (a, d) = halves(9.2, m.furrow);
    let mut plate = Plate::filled(half, |x, y| {
        let mut c = [0.0012, 0.0022, 0.0035];
        // Dye that is not in threads: more where the cell is thick.
        let (p, q) = (x * cs + y * sn, y * cs - x * sn);
        let r = (p.abs() - d).hypot(q);
        let round = (1.0 - (r / a).powi(2)).max(0.0).sqrt();
        let soft = 1.0 + 0.25 * noise(seed + 1, v(x, y, 0.0) * 0.6, 3);
        (0..3).for_each(|k| c[k] += 0.060 * green[k] * round * soft);
        for (i, &(ox, oy, nr, turn)) in others.iter().enumerate() {
            let (s, o) = turn.sin_cos();
            let (p, q) = ((x - ox) * o + (y - oy) * s, (y - oy) * o - (x - ox) * s);
            let e = (p / nr).hypot(q / (0.72 * nr)) * 1.0;
            let w = noise(seed + 20 + i as u64, v(x, y, 0.0) * 0.8, 4);
            let edge = 1.0 + 0.05 * noise(seed + 30 + i as u64, v(p, q, 0.0) * 0.15, 2);
            let n = smooth(0.62 * edge, 0.57 * edge, e);
            let clump = 0.30
                + 0.16 * w
                + 0.35 * smooth(0.45, 0.75, noise(seed + 40, v(x, y, 0.0) * 0.55, 2));
            // Nucleoli stay dark.
            let hole = [(0.18, 0.12), (-0.22, -0.10)]
                .iter()
                .map(|(h, k)| smooth(0.13, 0.09, (p / nr - h).hypot(q / nr - k)))
                .fold(0.0, f64::max);
            (0..3).for_each(|k| c[k] += n * clump * (1.0 - 0.75 * hole) * blue[k]);
            let edge = 1.55 + 0.45 * noise(seed + 60 + i as u64, v(p, q, 0.0) * 0.11, 2);
            let body = (1.0 - (e / edge).powi(2)).max(0.0);
            (0..3).for_each(|k| c[k] += 0.035 * green[k] * body * (1.0 - n));
        }
        c
    });
    // Threads from the centre beside each nucleus out to the edge of the cell. They grow and fall back at
    // random; the share of long ones follows from the rates.
    let cat = cx.si("bio.cells.catastrophe_rate")?;
    let (grow, shrink, rescue) = (0.12, 0.25, 0.005);
    let mean = (grow * shrink / (shrink * cat - grow * rescue).max(1e-6)).min(200.0);
    let flicker = (cx.time / 25.0).floor() as u32;
    for (i, &(ox, oy, nr, turn)) in others.iter().enumerate() {
        let hub = [ox + 0.50 * nr * turn.sin(), oy - 0.50 * nr * turn.cos()];
        for k in 0..230u32 {
            let u = |c| rng.uniform_f64(k, 40 + i as u32, c);
            let w = |c| rng.uniform_f64(k, 60 + i as u32 + 16 * flicker, c);
            let long = (-mean * (1.0 - 0.85 * w(0)).ln()).min(2.1 * nr) * (0.45 + 0.55 * u(1));
            let mut angle = 2.0 * PI * u(2);
            let mut p = hub;
            let mut path = vec![p];
            let step = 0.8;
            for j in 0..(long / step) as usize {
                // Bent around the nucleus and by chance.
                let (dx, dy) = (p[0] - ox, p[1] - oy);
                let e = dx.hypot(dy) / (0.62 * nr);
                angle += 0.22
                    * noise(
                        seed + 50,
                        v(p[0] * 0.10, p[1] * 0.10, 3.7 * f64::from(k)),
                        1,
                    );
                if e < 0.95 {
                    let away = dy.atan2(dx);
                    angle += 0.10 * (away - angle).sin();
                }
                p = [p[0] + step * angle.cos(), p[1] + step * angle.sin()];
                path.push(p);
                if j > 40 {
                    break;
                }
            }
            plate.thread(&path, 0.13, times(green, 0.022 + 0.026 * u(4)));
        }
        plate.dot(hub[0], hub[1], 0.5, times(green, 0.25));
    }
    // Spindle.
    let pole = 0.5 * m.poles;
    for side in [-1.0, 1.0] {
        let c = place(side * pole, 0.0);
        plate.dot(c[0], c[1], 0.55, times(green, 0.8));
        // Short rays outwards.
        for k in 0..90u32 {
            let u = |c: u32| rng.uniform_f64(k, 80 + flicker, c + if side > 0.0 { 10 } else { 0 });
            let t = 2.0 * PI * u(0);
            let reach = a + d - pole;
            let long = (1.0 + 4.5 * u(1)).min(0.9 * reach.max(1.0));
            let path: Vec<[f64; 2]> = (0..=5)
                .map(|j| {
                    let r = long * f64::from(j) / 5.0;
                    place(side * pole + r * t.cos(), r * t.sin() + 0.02 * r * r)
                })
                .collect();
            plate.thread(&path, 0.13, times(green, 0.06));
        }
        // Fibres to the chromosomes.
        for k in 0..46u32 {
            let u = |c| rng.uniform_f64(k, 90, c);
            let q = 4.1 * (2.0 * (f64::from(k) + 0.5) / 46.0 - 1.0);
            let stop = side * m.apart + side * 0.4;
            let n = 14;
            let path: Vec<[f64; 2]> = (0..=n)
                .map(|j| {
                    let t = f64::from(j) / f64::from(n);
                    let x = side * pole + (stop - side * pole) * t;
                    let y = q * (0.5 * PI * t).sin().powf(0.85) * (1.0 - 0.20 * (m.apart / pole));
                    place(x, y)
                })
                .collect();
            plate.thread(
                &path,
                0.15,
                times(
                    green,
                    (0.20 + 0.10 * u(0)) * (0.35 + 0.65 * m.plate) * (1.0 - 0.8 * m.loose),
                ),
            );
        }
    }
    // Fibres from pole to pole; the furrow presses them together.
    for k in 0..70u32 {
        let u = |c| rng.uniform_f64(k, 95, c);
        let q = 3.6 * (2.0 * u(0) - 1.0);
        let squeeze = 1.0 - 0.93 * m.furrow;
        let path: Vec<[f64; 2]> = (0..=20)
            .map(|j| {
                let t = f64::from(j) / 10.0 - 1.0;
                let bow = (1.0 - t.abs().powf(2.4)).max(0.0);
                let pinch = 1.0 - (1.0 - squeeze) * bell(t, 0.0, 0.75);
                place(0.92 * pole * t, q * bow * pinch)
            })
            .collect();
        plate.thread(&path, 0.14, times(green, 0.075 * (1.0 + 1.6 * m.furrow)));
    }
    // 46 chromosomes, each of two rods that part.
    for k in 0..46u32 {
        let u = |c| rng.uniform_f64(k, 99, c);
        let q = 4.3 * (2.0 * (f64::from(k) + 0.5) / 46.0 - 1.0);
        let wild = [(7.0 * (2.0 * u(0) - 1.0)) * 0.55, 6.0 * (2.0 * u(1) - 1.0)];
        for side in [-1.0, 1.0] {
            let x = wild[0] * (1.0 - m.plate) + 0.45 * (u(2) - 0.5) + side * (m.apart + 0.16);
            let y = wild[1] * (1.0 - m.plate) + q * m.plate * (1.0 - 0.22 * (m.apart / pole));
            // The arms trail behind the middle, more so at the ends of the plate.
            let trail = (m.apart / 2.0).min(1.0);
            let arm = 1.2 + 1.0 * u(3);
            let path: Vec<[f64; 2]> = (0..=8)
                .map(|j| {
                    let t = f64::from(j) / 4.0 - 1.0;
                    let back = trail * arm * t.abs();
                    let up = arm
                        * t
                        * (1.0 - 0.65 * trail)
                        * (0.35 + 0.65 * (1.0 - m.plate) + 0.2 * u(4));
                    place(x - side * back, y + up + 0.25 * q * 0.2 * back)
                })
                .collect();
            let weight = 0.16 * (1.0 - 0.45 * m.loose);
            plate.thread(&path, 0.34 + 0.35 * m.loose, times(blue, weight));
        }
    }
    plate.blur(0.10);
    // The camera saturates where many threads lie over each other.
    plate
        .p
        .par_iter_mut()
        .for_each(|c| *c = c.map(|x| 1.0 - (-1.15 * x).exp()));
    plate.shown(0.02)
}

pub(super) const CELL_DIVISION: Phenomenon = Phenomenon {
    id: "cell_division",
    label: "分裂する細胞（蛍光顕微鏡）",
    group: Group::Life,
    terms: &["PH-14-024", "PH-14-041"],
    about: "DNA を青、微小管を緑に光らせたヒトの培養細胞を蛍光顕微鏡で見た像を、接眼レンズの視野の大きさで置く。染色体が中央に並び、27 分で二つに分かれて毎分 1.5 µm ほどで極へ動き、体積を保ったまま細胞がくびれて二つになる。周りの細胞の微小管の長さは、伸びと急な縮みの速さから決まる分布の乱数で、25 秒ごとに入れ替わる。染色体の並び、くびれの形、時刻は代表的な経過（未照合）を式にしたもの",
    inputs: &[input("width", "視野の幅", "µm", 62.0, 15.0, 100.0), SEED],
    duration: Some(3600.0),
    view: VIEW,
    build: cell_division,
};

// ---------------------------------------------------------------- cilia

/// Beat of a cilium: angle from the upright (rad) and bend at the phase `p` (0 to 1). A stiff stroke takes a
/// quarter of the time, the bent way back the rest.
///
/// Terms: PH-14-046
fn beat(p: f64) -> (f64, f64) {
    let p = p.rem_euclid(1.0);
    if p < 0.25 {
        let t = smooth(0.0, 0.25, p);
        (0.95 - 1.9 * t, 0.10)
    } else {
        let t = (p - 0.25) / 0.75;
        (
            -0.95 + 1.9 * smooth(0.0, 1.0, t),
            0.10 + 1.7 * (PI * t).sin(),
        )
    }
}

fn cilia(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC111);
    let half = 0.5 * cx.get("width");
    let rate = cx.get("beat");
    let wave = cx.get("wave");
    let turn: f64 = 0.42;
    let (sn, cs) = turn.sin_cos();
    let to = |x: f64, y: f64| [x * cs - y * sn, x * sn + y * cs];
    // Slipper: blunt in front (+x), pointed behind; radius along the axis from −1 to 1.
    let long = 92.0;
    let radius = |t: f64| {
        let e = (1.0 - t.abs().powf(if t > 0.0 { 2.7 } else { 2.1 }))
            .max(0.0)
            .sqrt();
        27.0 * e * (1.0 - 0.16 * t)
    };
    // The groove of the mouth runs in from the front.
    let groove = |t: f64, a: f64| {
        let g = bell(t, 0.22, 0.42)
            * bell(
                (a - 1.05).sin() * 1.2 + if (a - 1.05).cos() < 0.0 { 9.0 } else { 0.0 },
                0.0,
                0.5,
            );
        1.0 - 0.30 * g
    };
    // Spin about the long axis.
    let spin = 2.0 * PI * cx.get("spin") * cx.time;
    let skin = |t: f64, a: f64| {
        let r = radius(t) * groove(t, a - spin);
        v(long * t, r * a.sin(), r * a.cos())
    };
    let warm = [1.0, 0.86, 0.58];
    let pale = [0.70, 0.86, 1.0];
    let mut plate = Plate::filled(half, |x0, y0| {
        let (x, y) = (x0 * cs + y0 * sn, y0 * cs - x0 * sn);
        let t = x / long;
        let mut c = [0.004, 0.006, 0.010];
        if t.abs() < 1.0 {
            let r = radius(t) * (0.5 * (groove(t, 0.5 * PI * y.signum() - spin) + 1.0));
            let q = y / r;
            if q.abs() < 1.0 {
                // Thickness, and a rim that scatters light sideways.
                let deep = (1.0 - q * q).sqrt();
                let rim = 0.30 * (1.0 - deep).powi(4) + 0.05;
                let grain = noise(seed + 1, v(x, y, 0.3 * spin) * 0.28, 4);
                let body = 0.12 * deep * (1.0 + 0.9 * grain);
                (0..3).for_each(|k| c[k] += rim * pale[k] + body.max(0.0) * warm[k]);
                // Rows of the feet of the cilia.
                let a = q.asin();
                let rows = (a * 26.0).sin() * (x * 1.9).sin();
                (0..3).for_each(|k| c[k] += 0.030 * rows.max(0.0) * pale[k] * deep);
            }
        }
        c
    });
    // Grains and crystals in the body.
    for i in 0..1500u32 {
        let u = |c| rng.uniform_f64(i, 1, c);
        let t = 1.8 * u(0) - 0.9;
        let a = 2.0 * PI * u(1) + spin;
        let r = 0.88 * u(2).sqrt();
        let p = skin(t, a);
        let c = to(p.x, p.y * r);
        let s = 0.35 + 0.75 * u(3).powi(3);
        let depth = 0.35 + 0.65 * u(4);
        plate.dot(c[0], c[1], s, times(mix(warm, pale, u(5)), 0.22 * depth));
    }
    // Food vacuoles full of algae, the large nucleus, two pulsing bubbles with their canals.
    for i in 0..11u32 {
        let u = |c| rng.uniform_f64(i, 2, c);
        let t = -0.75 + 1.2 * u(0);
        let a = 2.0 * PI * u(1) + spin;
        let p = skin(t, a);
        let c = to(p.x, 0.62 * p.y);
        let r = 3.2 + 2.8 * u(2);
        let hue = mix([0.62, 0.40, 0.12], [0.26, 0.42, 0.10], u(3));
        for k in 0..70u32 {
            let w = |c| rng.uniform_f64(k, 100 + i, c);
            let (q, b) = (r * w(0).sqrt(), 2.0 * PI * w(1));
            plate.dot(
                c[0] + q * b.cos(),
                c[1] + q * b.sin(),
                0.8,
                times(hue, 0.11),
            );
        }
    }
    let core = to(4.0, -3.0 * spin.cos());
    for (k, w) in [(0.0, 9.0), (6.0, 8.0), (-6.0, 8.0)] {
        plate.dot(core[0] + k * cs, core[1] + k * sn, w, times(pale, 0.055));
    }
    for (i, t) in [(0u32, 0.52), (1, -0.55)] {
        let p = skin(t, 1.0 + spin);
        let c = to(p.x, 0.5 * p.y);
        // Fills for ten seconds and empties at once.
        let full = ((cx.time + 5.0 * f64::from(i)) / 10.0).fract();
        let r = 2.2 + 4.0 * full.cbrt();
        for k in 0..60u32 {
            let b = 2.0 * PI * f64::from(k) / 60.0;
            plate.dot(
                c[0] + r * b.cos(),
                c[1] + r * b.sin(),
                0.5,
                times(pale, 0.16),
            );
        }
        for k in 0..6u32 {
            let b = 2.0 * PI * (f64::from(k) + 0.3) / 6.0;
            let e = |q: f64| [c[0] + q * b.cos(), c[1] + q * b.sin()];
            plate.thread(
                &[e(r + 1.0), e(r + 9.0 - 3.0 * full)],
                0.55,
                times(pale, 0.10),
            );
        }
    }
    // Cilia in rows over the whole body. Neighbours along the body beat a little later: a wave runs along.
    let reach = 11.0;
    let mut tips = Vec::new();
    for i in 0..86u32 {
        let t = -0.985 + 1.97 * (f64::from(i) + 0.5) / 86.0;
        let around = (2.0 * PI * radius(t) / 2.6).max(6.0) as u32;
        for j in 0..around {
            let u = |c| rng.uniform_f64(i * 128 + j, 3, c);
            let a = 2.0 * PI * (f64::from(j) + 0.35 * u(0)) / f64::from(around) + spin;
            let foot = skin(t, a);
            let e = 0.01;
            let along = (skin((t + e).min(0.999), a) - skin((t - e).max(-0.999), a)).normalized();
            let round = v(0.0, a.cos(), -a.sin());
            let up: V = round.cross(along).normalized();
            let up = if up.dot(v(0.0, a.sin(), a.cos())) < 0.0 {
                up * -1.0
            } else {
                up
            };
            // The wave runs at a slant to the stroke.
            let s = foot.x + 0.45 * radius(t) * (a - spin);
            let phase = rate * cx.time - s / wave + 0.05 * (u(1) - 0.5);
            let (lean, bend) = beat(phase);
            // The stroke goes backwards and a little to the side.
            let back = (along * -1.0 + round * 0.35).normalized();
            let mut p = foot;
            let mut path = vec![to(p.x, p.y)];
            let n = 7;
            let size = reach * (0.85 + 0.3 * u(2)) * if t < -0.93 { 1.6 } else { 1.0 };
            for k in 0..n {
                let q = (f64::from(k) + 0.5) / f64::from(n);
                let w = -lean + bend * (q - 0.35);
                p = p + (up * w.cos() + back * w.sin()) * (size / f64::from(n));
                path.push(to(p.x, p.y));
            }
            // Those on the far side are out of focus.
            let near = 0.5 + 0.5 * a.cos();
            plate.thread(
                &path,
                0.34 + 0.5 * (1.0 - near),
                times(pale, 0.012 + 0.022 * near),
            );
            tips.push(path[n as usize]);
        }
    }
    // Bacteria in the water around.
    for i in 0..150u32 {
        let u = |c| rng.uniform_f64(i, 5, c);
        let p = [
            1.1 * half * (2.0 * u(0) - 1.0),
            1.1 * half * (2.0 * u(1) - 1.0),
        ];
        let b = PI * u(2);
        let l = 1.0 + 1.5 * u(3);
        let s = 0.4 + 2.2 * u(4).powi(2);
        plate.thread(
            &[p, [p[0] + l * b.cos(), p[1] + l * b.sin()]],
            s,
            times(pale, 0.10 / s),
        );
    }
    plate.blur(0.18);
    plate
        .p
        .par_iter_mut()
        .for_each(|c| *c = c.map(|x| 1.0 - (-1.5 * x).exp()));
    plate.shown(0.2)
}

pub(super) const CILIA: Phenomenon = Phenomenon {
    id: "cilia",
    label: "ゾウリムシの繊毛の波（暗視野の顕微鏡）",
    group: Group::Life,
    terms: &["PH-14-046"],
    about: "暗い背景に、散乱した光だけで見るゾウリムシの像を、接眼レンズの視野の大きさで置く。約 3500 本の繊毛が、速く伸びて打つ動きと曲がって戻る動きを繰り返し、隣が少し遅れるので波が体を走る。体は回りながら進み、像はカメラが追っている。打つ速さ、波の長さは代表値（未照合）。体の形、中の粒、食べた藻の場所は決めた形と乱数で、水の流れは計算しない",
    inputs: &[
        input("beat", "打つ回数", "1/s", 20.0, 0.0, 40.0),
        input("wave", "波の長さ", "µm", 11.0, 5.0, 40.0),
        input("spin", "体の回る速さ", "1/s", 0.8, 0.0, 3.0),
        input("width", "視野の幅", "µm", 236.0, 60.0, 500.0),
        SEED,
    ],
    duration: Some(2.0),
    view: VIEW,
    build: cilia,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_red_cell_holds_ninety_femtolitres() {
        let n = 4000;
        let volume: f64 = (0..n)
            .map(|i| {
                let r = 3.91 * (f64::from(i) + 0.5) / f64::from(n);
                2.0 * PI * r * red_cell(r) * 3.91 / f64::from(n)
            })
            .sum();
        // 94 µm³ (Evans & Fung 1972).
        assert!((volume - 94.0).abs() < 3.0, "{volume}");
        assert!(red_cell(0.0) < 0.5 * red_cell(2.8));
    }

    #[test]
    fn cells_shrink_to_the_balance_of_pressure() {
        // Boyle and van 't Hoff: (V − b) Π is constant.
        let end = 0.1 + 0.9 * 350.0 / 700.0;
        assert!((protoplast(700.0, 2e4, 1.0) - end).abs() < 1e-3);
        // Weak solution: the wall holds the cell.
        assert!((protoplast(100.0, 2e4, 1.0) - 1.0).abs() < 0.03);
    }

    #[test]
    fn the_halves_keep_the_volume() {
        let (a, d) = halves(9.2, 1.0);
        // Two separate balls have the radius r / 2^(1/3).
        assert!(
            (a - 9.2 / 2f64.cbrt()).abs() < 0.12 && d > 0.95 * a,
            "{a} {d}"
        );
        assert!((halves(9.2, 0.0).0 - 9.2).abs() < 1e-6);
        // Four minutes after the split: 8 µm from the middle at most, less than the pole.
        let m = mitosis(30.0);
        assert!(m.apart < 0.5 * m.poles && m.apart > 3.0);
    }

    #[test]
    fn a_beat_closes() {
        let (a, b) = (beat(0.0), beat(1.0 - 1e-12));
        assert!((a.0 - b.0).abs() < 1e-6 && (a.1 - b.1).abs() < 1e-6);
    }
}
