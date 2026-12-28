//! Muddy river that meets a clear one: the silt shows how the two waters roll up along their border.
//!
//! Terms: PH-05-057, PH-05-084

use std::f64::consts::PI;
use std::sync::Arc;

use echo_core::rng::Rng;
use echo_core::spectral::Spectrum;
use echo_light::geometry::{HerdCopy, Mesh};
use echo_light::integrator::Material;
use echo_optmat::ocean::water_body::WaterBody;
use rayon::prelude::*;

use super::ridges::{crown, fir};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, noise, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::{Cx, Parts, rgb};

/// Half width of the joined river, m, and the way below the tip of land that is followed.
const HALF: f64 = 30.0;
const REACH: f64 = 156.0;
/// Place of the tip along `z`.
const TIP: f64 = -120.0;

/// Table of a smooth random field, 0.5 m between the nodes.
struct Table {
    n: [usize; 2],
    a: Vec<f64>,
}

impl Table {
    fn new(seed: u64, n: [usize; 2], size: f64, octaves: u32) -> Self {
        let a = (0..n[0] * n[1])
            .into_par_iter()
            .map(|k| {
                let p = v((k % n[0]) as f64, 0.0, (k / n[0]) as f64) * (0.5 / size);
                noise(seed, p, octaves)
            })
            .collect();
        Self { n, a }
    }

    /// Value at a place in m, and its slopes per m.
    fn at(&self, x: f64, y: f64) -> [f64; 3] {
        let f = |p: f64, n: usize| {
            let q = (2.0 * p).clamp(0.0, (n - 2) as f64 + 0.999);
            (q as usize, q.fract())
        };
        let ((i, s), (j, t)) = (f(x, self.n[0]), f(y, self.n[1]));
        let g = |i: usize, j: usize| self.a[j * self.n[0] + i];
        let (a, b, c, d) = (g(i, j), g(i + 1, j), g(i, j + 1), g(i + 1, j + 1));
        [
            (a * (1.0 - s) + b * s) * (1.0 - t) + (c * (1.0 - s) + d * s) * t,
            2.0 * ((b - a) * (1.0 - t) + (d - c) * t),
            2.0 * ((c - a) * (1.0 - s) + (d - b) * s),
        ]
    }
}

/// Border between two streams of the speeds `fast` (at `x < 0`) and `slow`. Behind the tip the jump of the
/// speed is a sheet of vortices: `Γ = (U₁ − U₂) (U₁ + U₂) / 2 · dt` leaves it in each step and drifts in the
/// flow of all the others (method of Rosenhead with round cores).
pub(super) struct Border {
    fast: f64,
    slow: f64,
    dt: f64,
    /// Speeds that the vortices give to the water on a coarse net, for each step.
    nets: Vec<Vec<[f64; 2]>>,
}

const NET: (usize, usize, f64) = (41, 109, 1.5);

impl Border {
    pub(super) fn new(fast: f64, slow: f64, seconds: f64, seed: u64) -> Self {
        let mean = 0.5 * (fast + slow);
        let dt = 0.45;
        let rng = Rng::new(seed, 0x5057);
        let gamma = (fast - slow) * mean * dt;
        let core2 = 1.1f64 * 1.1;
        // The sheet between the rivers above the tip does not move.
        let fixed: Vec<[f64; 2]> = (1..500)
            .map(|k| [0.0, -(f64::from(k) - 0.5) * mean * dt])
            .collect();
        let mut free: Vec<[f64; 2]> = Vec::new();
        // The fast water at `x < 0` goes ahead of the slow one: this sign turns `∂/∂x` of the speed downwards.
        let pull = |p: [f64; 2], all: &[[f64; 2]]| -> [f64; 2] {
            let (mut a, mut b) = (0.0, 0.0);
            for q in all {
                let (x, y) = (p[0] - q[0], p[1] - q[1]);
                let w = gamma / (2.0 * PI) / (x * x + y * y + core2);
                a += w * y;
                b -= w * x;
            }
            [a, b]
        };
        let steps = ((REACH / mean * 1.35 + seconds) / dt) as u32;
        let mut nets = Vec::new();
        for k in 0..steps {
            let shake = |s: u32, w: f64| {
                let t = f64::from(k) * dt / w;
                noise(seed + u64::from(s), v(t, 0.0, 0.0), 2)
            };
            free.push([
                0.25 * shake(1, 4.0)
                    + 0.5 * shake(2, 13.0)
                    + 0.06 * (rng.uniform_f64(k, 0, 0) - 0.5),
                0.5 * mean * dt,
            ]);
            let all: Vec<[f64; 2]> = free.iter().chain(&fixed).copied().collect();
            let net: Vec<[f64; 2]> = (0..NET.0 * NET.1)
                .into_par_iter()
                .map(|i| {
                    let x = ((i % NET.0) as f64 - 20.0) * NET.2;
                    let y = (i / NET.0) as f64 * NET.2 - 2.0;
                    let u = pull([x, y], &all);
                    [u[0], u[1] + mean]
                })
                .collect();
            let moves: Vec<[f64; 2]> = free.par_iter().map(|p| pull(*p, &all)).collect();
            for (p, u) in free.iter_mut().zip(moves) {
                p[0] += dt * u[0];
                p[1] += dt * (u[1] + mean);
            }
            free.retain(|p| p[1] < REACH + 25.0);
            nets.push(net);
        }
        Self {
            fast,
            slow,
            dt,
            nets,
        }
    }

    /// Number of steps that were followed.
    #[cfg(test)]
    pub(super) fn steps(&self) -> usize {
        self.nets.len()
    }

    /// Velocity in the step `k` at `(x, y)`, `y` downstream.
    pub(super) fn speed(&self, k: usize, x: f64, y: f64) -> [f64; 2] {
        let net = &self.nets[k];
        let p = (x / NET.2 + 20.0).clamp(0.0, NET.0 as f64 - 1.001);
        let q = ((y + 2.0) / NET.2).clamp(0.0, NET.1 as f64 - 1.001);
        let (i, j, s, t) = (p as usize, q as usize, p.fract(), q.fract());
        let g = |i: usize, j: usize, c: usize| net[j * NET.0 + i][c];
        std::array::from_fn(|c| {
            (g(i, j, c) * (1.0 - s) + g(i + 1, j, c) * s) * (1.0 - t)
                + (g(i, j + 1, c) * (1.0 - s) + g(i + 1, j + 1, c) * s) * t
        })
    }

    /// Where the water that is now at `(x, y)` passed the tip, and how long ago.
    fn origin(&self, mut x: f64, mut y: f64, eddies: &Table) -> (f64, f64) {
        let mean = 0.5 * (self.fast + self.slow);
        let mut age = 0.0;
        for k in (0..self.nets.len()).rev() {
            if y <= 0.0 {
                break;
            }
            let at = |x: f64, y: f64| {
                let u = self.speed(k, x, y);
                // Eddies from the bed drift with the river: a few per cent of its speed (unverified).
                let e = eddies.at(x + 40.0, y + mean * age + 20.0);
                let gain = 0.055 * mean * 3.0;
                [u[0] + gain * e[2], u[1] - gain * e[1]]
            };
            let a = at(x, y);
            let b = at(x - 0.5 * self.dt * a[0], y - 0.5 * self.dt * a[1]);
            x -= self.dt * b[0];
            y -= self.dt * b[1];
            age += self.dt;
        }
        (x, age)
    }
}

/// Share of the light that water `deep` metres deep with `silt` (g/m³) in it sends back up: deep water
/// `0.33 b_b / (a + b_b)` (Morel & Prieur 1977), and what is left of a stony bed below. Silt swallows
/// `0.045 m²/g` at 440 nm, less towards the red, and sends back `0.011 m²/g` (typical, unverified).
pub(super) fn upwelling(silt: f64, deep: f64) -> Spectrum {
    rgb::sampled(move |l| {
        let Ok(w) = WaterBody::pure_water(l, 15.0) else {
            return 0.0;
        };
        let nm = l.value() * 1e9;
        let a = w.c() - w.b()
            + 0.12 * (-0.015 * (nm - 440.0)).exp()
            + silt * 0.045 * (-0.009 * (nm - 440.0)).exp();
        let back = 0.5 * w.b() + 0.011 * silt;
        let far = 0.33 * back / (a + back);
        let left = (-2.0 * 1.2 * (a + back) * deep).exp();
        let bed = 0.05 + 0.09 * (nm - 400.0) / 300.0;
        far * (1.0 - left) + bed * left
    })
}

/// Bend of the river: everything is moved sideways by this.
fn bend(z: f64) -> f64 {
    11.0 * ((z - TIP) / 75.0).sin() * (-((z - TIP) / 260.0).powi(2)).exp()
}

/// Distance (m) of a place on straight land from the water; negative in it.
fn dry(x: f64, z: f64) -> f64 {
    let up = (TIP - z).max(0.0);
    let wild = 2.6 * noise(5701, v(x / 26.0, 0.0, z / 26.0), 3);
    let outer = (x.abs() - (HALF + 0.55 * up)) * 0.9 + wild;
    let wedge = if z < TIP {
        ((0.55 * up + 0.4 - x.abs()) * 0.88 + wild * (up / 20.0).min(1.0)).min(up)
    } else {
        f64::MIN
    };
    outer.max(wedge)
}

fn height(x: f64, z: f64) -> f64 {
    let d = dry(x, z);
    let t = (d / 9.0).clamp(0.0, 1.0);
    let bank = 2.6 * t * t * (3.0 - 2.0 * t) + 0.035 * d.clamp(-20.0, 9.0);
    bank + 0.12 * noise(5702, v(x / 1.8, 0.0, z / 1.8), 3)
        + 9.0 * ((d - 30.0) / 260.0).clamp(0.0, 1.0) * (1.0 + noise(5703, v(x, 0.0, z) * 0.012, 3))
}

pub(super) fn muddy_plume(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x5084);
    let (fast, slow) = (cx.get("muddy_speed"), cx.get("clear_speed"));
    let border = Border::new(fast, slow, cx.time, 5710 + seed);
    let eddies = Table::new(5720 + seed, [170, 1000], 7.0, 4);
    let streaks = Table::new(5730 + seed, [170, 1000], 9.0, 4);
    let (mud, clean) = (cx.get("silt"), cx.get("clear_silt"));
    // Silt that comes down the rivers: uneven, as it is stirred up from the bed.
    let brought = |x: f64, ago: f64, side: f64| {
        let s = streaks.at(x + 40.0, (0.7 * ago + 10.0).clamp(0.0, 490.0))[0];
        if side < 0.0 {
            mud * (0.9 * s).exp()
        } else {
            clean * (0.8 * s).exp()
        }
    };
    let (nx, nz) = (460, 1130);
    let (wide, cell) = (2.0 * HALF + 8.0, REACH / nz as f64);
    let place = |i: usize, j: usize| (wide * (i as f64 / nx as f64 - 0.5), j as f64 * cell);
    let mut silt: Vec<f64> = (0..(nx + 1) * (nz + 1))
        .into_par_iter()
        .map(|k| {
            let (x, y) = place(k % (nx + 1), k / (nx + 1));
            let (from, age) = border.origin(x, y, &eddies);
            brought(from, age, from)
        })
        .collect();
    // Eddies smaller than those that are followed mix neighbours, the more the longer ago the waters met: some
    // half a metre at the lower end (unverified).
    for _ in 0..16 {
        let old = silt.clone();
        for j in 1..nz {
            let w = 0.05 + 0.20 * j as f64 / nz as f64;
            for i in 1..nx {
                let k = j * (nx + 1) + i;
                let around = old[k - 1] + old[k + 1] + old[k - nx - 1] + old[k + nx + 1];
                silt[k] = (1.0 - 0.8 * 4.0 * w * 0.9) * old[k] + 0.8 * w * 0.9 * around;
            }
        }
    }
    // The face of the water in parts of equal silt.
    let bins = 22;
    let (least, most) = (0.35 * clean.max(0.1), 2.2 * mud.max(clean).max(0.2));
    let of = |c: f64| {
        let q = (c / least).max(1.0).ln() / (most / least).ln();
        ((q * f64::from(bins)) as usize).min(bins as usize - 1)
    };
    let mut parts: Vec<Surf> = vec![Surf::default(); bins as usize];
    let mut face = |s: Surf, c: &dyn Fn(usize) -> f64| {
        let mut known = vec![u32::MAX; s.v.len() * bins as usize];
        for t in &s.t {
            let mean = t.iter().map(|&i| c(i as usize).ln()).sum::<f64>() / 3.0;
            let b = of(mean.exp());
            let corner = t.map(|i| {
                let slot = &mut known[b * s.v.len() + i as usize];
                if *slot == u32::MAX {
                    *slot = parts[b].v.len() as u32;
                    parts[b].v.push(s.v[i as usize]);
                }
                *slot
            });
            parts[b].t.push(corner);
        }
    };
    let main = Surf::grid(nx, nz, false, |a, b| {
        let z = TIP + REACH * b;
        v(wide * (a - 0.5) + bend(z), 0.0, z)
    });
    // Seen from above.
    let up = |mut s: Surf| {
        let [a, b, c] = s.t[0].map(|i| s.v[i as usize]);
        if (b - a).cross(c - a).y < 0.0 {
            s.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        s
    };
    face(up(main), &|i| silt[i]);
    for side in [-1.0, 1.0] {
        let (na, nb) = (70, 420);
        let far = 420.0;
        let u = if side < 0.0 { fast } else { slow };
        let across = |a: f64, d: f64| side * (0.55 * d + (HALF + 4.0) * a);
        let s = Surf::grid(na, nb, false, |a, b| {
            let d = far * b * b;
            v(across(a, d) + bend(TIP - d), 0.0, TIP - d)
        });
        face(up(s), &|i| {
            let (a, b) = (
                (i % (na + 1)) as f64 / na as f64,
                (i / (na + 1)) as f64 / nb as f64,
            );
            // This water will pass the tip later.
            let x = side * (HALF + 4.0) * a;
            let s = streaks.at(x + 40.0, 10.0)[0];
            let s2 = streaks.at(x + 40.0, (12.0 + far * b * b / u * 0.7).min(490.0))[0];
            let t = (far * b * b / 20.0).min(1.0);
            let s = s * (1.0 - t) + s2 * t;
            if side < 0.0 {
                mud * (0.9 * s).exp()
            } else {
                clean * (0.8 * s).exp()
            }
        });
    }
    let deep = cx.get("deep");
    let mut out = Vec::new();
    for (b, s) in parts.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let c = least * (most / least).powf((b as f64 + 0.5) / f64::from(bins));
        let body = upwelling(c, deep);
        let water = Kit {
            tones: vec![body.clone(), body],
            tone: grain(0.5, (0.0, 1.0), Vec::new()),
            index: 1.34,
            alpha: grain(0.05, (0.03, 0.2), vec![fractal([14.0; 3], 4, 0.07, 5740)]),
            relief: Some(grain(
                0.0,
                (-10.0, 10.0),
                vec![
                    fractal([1.6; 3], 5, 0.034, 5741),
                    fractal([11.0; 3], 3, 0.085, 5742),
                ],
            )),
            through: 0.0,
            lying: false,
        };
        out.push(s.with(water.made()?)?);
    }

    // Land.
    let mut land = Surf::grid(620, 760, false, |a, b| {
        let t = 2.0 * a - 1.0;
        let x = t * (70.0 + 330.0 * t.abs().powi(3));
        v(x, 0.0, 45.0 - 170.0 * b - 480.0 * b.powi(4))
    });
    land.v.par_iter_mut().for_each(|p| p.y = height(p.x, p.z));
    let mut shore = Surf {
        v: land.v.clone(),
        t: Vec::new(),
    };
    let mut meadow = shore.clone();
    for t in &land.t {
        let q = t.map(|i| land.v[i as usize]);
        let c = (q[0] + q[1] + q[2]) * (1.0 / 3.0);
        if c.y < -0.7 {
            continue;
        }
        let rough = 7.0 * noise(5704, v(c.x / 19.0, 0.0, c.z / 19.0), 5);
        if dry(c.x, c.z) < 2.6 + rough.max(-1.6) {
            shore.t.push(*t);
        } else {
            meadow.t.push(*t);
        }
    }
    for s in [&mut shore, &mut meadow] {
        s.map(|p| v(p.x + bend(p.z), p.y, p.z));
        up_all(s);
    }
    out.push(shore.round(stuff::gravel_bed(0.05, 5750)?)?);
    out.push(meadow.round(grassland()?)?);

    // Woods: open near the water, bushes on the banks.
    let pitch = 5.6;
    let mut sown: [Vec<HerdCopy>; 2] = [Vec::new(), Vec::new()];
    for j in 0..((560.0 / pitch) as u32) {
        for i in 0..((680.0 / pitch) as u32) {
            let u = |k| rng.uniform_f64(i, 100 + j, k);
            let x = -340.0 + pitch * (f64::from(i) + u(0));
            let z = 45.0 - pitch * (f64::from(j) + u(1));
            let d = dry(x, z);
            let glade = noise(5760, v(x / 45.0, 0.0, z / 45.0), 3);
            if d < 4.5 + 2.0 * u(2) || glade > 0.22 + 0.25 * u(3) {
                continue;
            }
            // Low willows by the water, taller trees behind.
            let grown = ((d - 5.0) / 16.0).clamp(0.0, 1.0);
            let high = (2.4 + 2.0 * u(4)) * (1.0 - grown) + (9.0 + 7.0 * u(4)) * grown;
            let is_fir = grown > 0.7 && u(5) < 0.16;
            sown[usize::from(is_fir)].push(HerdCopy {
                mesh: (u(6) * 5.0) as u32,
                rotation: upright(
                    v(0.1 * (u(7) - 0.5), 1.0, 0.1 * (u(8) - 0.5)),
                    2.0 * PI * u(9),
                ),
                scale: high * if is_fir { 1.25 } else { 1.0 },
                position: v(x + bend(z), height(x, z) - 0.2, z),
            });
        }
    }
    let kinds = |f: &dyn Fn(u32) -> Surf| -> Result<Vec<Arc<Mesh>>, String> {
        (0..5).map(|k| shared(f(k), false)).collect()
    };
    let [broad, firs] = sown;
    out.push(herd(
        kinds(&|k| crown(&rng, 80 + k, 2600))?,
        broad,
        stuff::leaf(
            &[
                [0.030, 0.066, 0.016],
                [0.055, 0.110, 0.022],
                [0.090, 0.155, 0.034],
                [0.150, 0.190, 0.050],
            ],
            5770,
        )?,
    ));
    out.push(herd(
        kinds(&|k| fir(&rng, 60 + k))?,
        firs,
        stuff::leaf(
            &[
                [0.016, 0.036, 0.015],
                [0.028, 0.058, 0.020],
                [0.048, 0.085, 0.028],
            ],
            5775,
        )?,
    ));
    Ok(out.into())
}

/// Rough grass with drier patches and paths of deer.
fn grassland() -> Result<Material, String> {
    Kit {
        tones: [
            [0.045, 0.055, 0.022],
            [0.080, 0.090, 0.036],
            [0.130, 0.125, 0.055],
            [0.210, 0.175, 0.095],
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.42,
            (0.0, 1.0),
            vec![
                fractal([13.0; 3], 5, 0.42, 5756),
                fractal([0.9; 3], 4, 0.26, 5757),
            ],
        ),
        index: 1.0,
        alpha: grain(0.6, (0.3, 0.9), Vec::new()),
        relief: Some(grain(
            0.0,
            (-10.0, 10.0),
            vec![fractal([0.9; 3], 4, 0.09, 5758)],
        )),
        through: 0.0,
        lying: false,
    }
    .made()
}

/// Turns all triangles so that they look up.
fn up_all(s: &mut Surf) {
    let v = &s.v;
    s.t.iter_mut().for_each(|t| {
        let [a, b, c] = t.map(|i| v[i as usize]);
        if (b - a).cross(c - a).y < 0.0 {
            t.swap(1, 2);
        }
    });
}
