//! Thin layers: fingers between glass plates, cells in warm oil, tears of wine, coffee stains.

use std::f64::consts::PI;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_fluid::drops_and_spray::evaporation_flux;
use echo_light::integrator::extended::surface::SheetKind;
use rayon::prelude::*;

use super::tools::{blend, light_pad, painted, plain_glass, text, tint};
use crate::fields::stretched;
use crate::gallery::{Light, View};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, metal, sheet_of};
use crate::{Cx, Group, Parts, Phenomenon, flat, input, phases, rgb, stuff};

/// Air pushed into a viscous liquid between two plates.
///
/// The mean flow follows Darcy's law `u = −(b²/12μ) ∇p` with `∇²p = 0`; the air has one pressure, and at its
/// edge the liquid is lower by `γ κ` (Saffman & Taylor 1958; McLean & Saffman 1981). Cells fill with air in
/// proportion to the flow that leaves them.
struct Plates {
    n: usize,
    cell: f64,
    /// `b² / 12 μ`, m² Pa⁻¹ s⁻¹.
    mobility: f64,
    tension: f64,
    push: f64,
}

impl Plates {
    /// Share of air in each cell after `time` seconds.
    fn run(&self, time: f64, seed: u64) -> Vec<f64> {
        let n = self.n;
        let at = |i: usize, j: usize| j * n + i;
        let middle = 0.5 * n as f64;
        let far = |i: usize, j: usize| (i as f64 + 0.5 - middle).hypot(j as f64 + 0.5 - middle);
        let rim = middle - 2.0;
        let rng = Rng::new(seed, 0x5AFF);
        // The edge of the first bubble is slightly uneven.
        let uneven: Vec<(f64, f64)> = (2..14u32)
            .map(|k| {
                (
                    0.35 * (rng.uniform_f64(k, 0, 0) - 0.5),
                    2.0 * PI * rng.uniform_f64(k, 0, 1),
                )
            })
            .collect();
        let mut air: Vec<f64> = (0..n * n)
            .map(|q| {
                let (i, j) = (q % n, q / n);
                let a = (j as f64 + 0.5 - middle).atan2(i as f64 + 0.5 - middle);
                let r = 9.0
                    + uneven
                        .iter()
                        .enumerate()
                        .map(|(k, (s, p))| s * ((k + 2) as f64 * a + p).sin())
                        .sum::<f64>();
                (r - far(i, j) + 0.5).clamp(0.0, 1.0)
            })
            .collect();
        let mut p = vec![0.0f64; n * n];
        let reach = 6i64;
        let disc: Vec<(i64, i64)> = (-reach..=reach)
            .flat_map(|j| (-reach..=reach).map(move |i| (i, j)))
            .filter(|(i, j)| i * i + j * j <= reach * reach)
            .collect();
        let mut now = 0.0;
        for step in 0..4000 {
            if now >= time {
                break;
            }
            // Pressure at the edge of the air from the share of air within `reach`: for an edge of the
            // curvature κ it is 1/2 − κ R / 3π.
            let edge: Vec<Option<f64>> = (0..n * n)
                .into_par_iter()
                .map(|q| {
                    let (i, j) = ((q % n) as i64, (q / n) as i64);
                    let m = n as i64;
                    if air[q] < 1.0 || i < reach || j < reach || i >= m - reach || j >= m - reach {
                        return None;
                    }
                    let liquid = [q - 1, q + 1, q - n, q + n].iter().any(|&k| air[k] < 1.0);
                    if !liquid {
                        return Some(self.push);
                    }
                    let share: f64 = disc
                        .iter()
                        .map(|(a, b)| air[((j + b) * m + i + a) as usize])
                        .sum::<f64>()
                        / disc.len() as f64;
                    let bend = 3.0 * PI / (reach as f64 * self.cell) * (0.5 - share);
                    Some(self.push - self.tension * bend)
                })
                .collect();
            // Laplace's equation by over-relaxation from the last pressure, odd and even cells in turn.
            let sweeps = if step == 0 { 600 } else { 10 };
            for sweep in 0..2 * sweeps {
                let odd = sweep % 2;
                let old = &p;
                let next: Vec<f64> = (0..n * n)
                    .into_par_iter()
                    .with_min_len(8 * n)
                    .map(|q| {
                        let (i, j) = (q % n, q / n);
                        if (i + j) % 2 != odd {
                            return old[q];
                        }
                        if let Some(e) = edge[q] {
                            return e;
                        }
                        if far(i, j) > rim {
                            return 0.0;
                        }
                        let mean = 0.25 * (old[q - 1] + old[q + 1] + old[q - n] + old[q + n]);
                        old[q] + 1.86 * (mean - old[q])
                    })
                    .collect();
                p = next;
            }
            let fill: Vec<f64> = (0..n * n)
                .into_par_iter()
                .map(|q| {
                    let (i, j) = (q % n, q / n);
                    if edge[q].is_some() || air[q] >= 1.0 || far(i, j) > rim {
                        return 0.0;
                    }
                    // Also over the corners, so that the grid favours no direction.
                    [q - 1, q + 1, q - n, q + n]
                        .iter()
                        .map(|&k| (k, 2.0 / 3.0))
                        .chain(
                            [q - n - 1, q - n + 1, q + n - 1, q + n + 1]
                                .iter()
                                .map(|&k| (k, 1.0 / 6.0)),
                        )
                        .filter(|&(k, _)| air[k] >= 1.0)
                        .map(|(k, w)| w * (p[k] - p[q]).max(0.0))
                        .sum::<f64>()
                        * self.mobility
                        / (self.cell * self.cell)
                })
                .collect();
            let most = fill.iter().copied().fold(1e-30, f64::max);
            let dt = (0.34 / most).min(time - now);
            for (a, f) in air.iter_mut().zip(&fill) {
                *a = (*a + f * dt).min(1.0);
                if *a > 0.995 {
                    *a = 1.0;
                }
            }
            now += dt;
            // Air has come out at the rim.
            if (0..n * n).any(|q| air[q] >= 1.0 && far(q % n, q / n) > 0.93 * rim) {
                break;
            }
            let _ = at;
        }
        air
    }
}

fn fingers(cx: &Cx) -> Result<Parts, String> {
    let n = 300;
    let wide = 0.20;
    let gap = 1e-3 * cx.get("gap");
    let plates = Plates {
        n,
        cell: wide / n as f64,
        mobility: gap * gap / (12.0 * cx.get("viscosity")),
        tension: 0.063,
        push: cx.get("push"),
    };
    let air = plates.run(cx.time, cx.count("seed") as u64);
    let thick = 0.006;
    let foot = 0.004;
    let half = 0.5 * wide;
    let y = foot + thick;
    let disc = |r: f64, a: f64, b: f64, hole: f64| {
        let e = 0.0006;
        let mut p = vec![
            (hole, a),
            (r - e, a),
            (r, a + e),
            (r, b - e),
            (r - e, b),
            (hole, b),
        ];
        if hole > 0.0 {
            p.push((hole, a));
        }
        Surf::lathe(&p, 200)
    };
    let mut glass = disc(half + 0.012, foot, y, 0.0);
    glass.add(disc(half + 0.004, y + gap, y + gap + thick, 0.0025));
    // Dyed glycerol fills the gap; the film of it that stays on the glass behind the air is left out.
    let dye = rgb::sampled(tint([0.03, 0.12, 0.55], 0.5 * gap));
    let (lo, hi) = (v(-half, y, -half), v(half, y + gap, half));
    let liquid = stretched(
        (lo, hi),
        [2 * n, 2, 2 * n],
        |p| {
            let r = p.x.hypot(p.z);
            let (a, b) = (
                ((p.x + half) / plates.cell - 0.5).clamp(0.0, (n - 2) as f64 + 0.999),
                ((p.z + half) / plates.cell - 0.5).clamp(0.0, (n - 2) as f64 + 0.999),
            );
            let (i, j) = (a as usize, b as usize);
            let (s, t) = (a - i as f64, b - j as f64);
            let q = |i: usize, j: usize| air[(j.min(n - 1)) * n + i.min(n - 1)];
            let share = (q(i, j) * (1.0 - s) + q(i + 1, j) * s) * (1.0 - t)
                + (q(i, j + 1) * (1.0 - s) + q(i + 1, j + 1) * s) * t;
            let inside = ((half - 3.0 * plates.cell - r) / plates.cell + 0.5).clamp(0.0, 1.0);
            // The edge is as sharp as the meniscus: half of the gap.
            inside * (0.5 - (share - 0.5) * 2.2).clamp(0.0, 1.0)
        },
        dye,
        flat(0.0),
        phases::hg(0.0)?,
    )?;
    // Nozzle in the middle, a white sheet below, rubber feet.
    let nozzle = Surf::lathe(
        &[
            (0.0, y + gap + 0.001),
            (0.0024, y + gap + 0.001),
            (0.0024, y + gap + thick + 0.0002),
            (0.006, y + gap + thick + 0.0002),
            (0.006, y + gap + thick + 0.008),
            (0.0028, y + gap + thick + 0.010),
            (0.0028, y + gap + thick + 0.030),
            (0.0, y + gap + thick + 0.030),
        ],
        48,
    );
    let hose = Surf::tube(
        &(0..=40)
            .map(|i| {
                let q = f64::from(i) / 40.0;
                v(
                    -0.13 * q * q,
                    y + gap + thick + 0.022 + 0.045 * (PI * (0.15 + 0.85 * q)).sin() - 0.02 * 0.45,
                    -0.20 * q.powf(1.3),
                )
            })
            .collect::<Vec<_>>(),
        20,
        |_| 0.0036,
    );
    let mut feet = Surf::default();
    for i in 0..4 {
        let (s, c) = (PI * (0.25 + 0.5 * f64::from(i))).sin_cos();
        let mut f = Surf::lathe(
            &[
                (0.0, 0.0002),
                (0.007, 0.0002),
                (0.006, foot - 2e-5),
                (0.0, foot - 2e-5),
            ],
            32,
        );
        f.map(|p| p + v(half * c, 0.0, half * s));
        feet.add(f);
    }
    let rise = 0.008;
    let mut primitives = vec![light_pad(v(-0.155, 0.0, -0.125), v(0.155, rise, 0.125))?];
    let mut rest = vec![
        glass.with(plain_glass()?)?,
        nozzle.with(metal("Cr", 0.15)?)?,
        hose.round(stuff::glaze([0.05, 0.05, 0.05], 0.25, 851)?)?,
        feet.with(stuff::glaze([0.03, 0.03, 0.03], 0.4, 852)?)?,
    ];
    let lifted = Parts {
        primitives: std::mem::take(&mut rest),
        volumes: vec![liquid],
        ..Parts::default()
    }
    .placed(&crate::Placement {
        position: v(0.0, rise, 0.0),
        ..crate::Placement::default()
    })?;
    primitives.extend(lifted.primitives);
    Ok(Parts {
        primitives,
        volumes: lifted.volumes,
        ..Parts::default()
    })
}

/// Fourier transform of a square of `2^m` values a side, in place; `back` undoes it.
fn fourier(a: &mut Vec<Complex64>, n: usize, back: bool) {
    let sign = if back { 1.0 } else { -1.0 };
    let turns: Vec<Complex64> = (0..n / 2)
        .map(|k| {
            let (s, c) = (sign * 2.0 * PI * k as f64 / n as f64).sin_cos();
            Complex64::new(c, s)
        })
        .collect();
    let line = |x: &mut [Complex64]| {
        let bits = n.trailing_zeros();
        for i in 0..n {
            let j = i.reverse_bits() >> (usize::BITS - bits);
            if i < j {
                x.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            for block in x.chunks_mut(len) {
                let (p, q) = block.split_at_mut(len / 2);
                for (k, (p, q)) in p.iter_mut().zip(q).enumerate() {
                    let t = *q * turns[k * (n / len)];
                    (*p, *q) = (*p + t, *p - t);
                }
            }
            len *= 2;
        }
    };
    for _ in 0..2 {
        a.par_chunks_mut(n).for_each(line);
        let b = &*a;
        *a = (0..n * n)
            .into_par_iter()
            .with_min_len(4096)
            .map(|q| b[(q % n) * n + q / n])
            .collect();
    }
    if back {
        let k = 1.0 / (n * n) as f64;
        a.iter_mut()
            .for_each(|x| *x = Complex64::new(x.re * k, x.im * k));
    }
}

/// Pattern of a layer just above the start of convection: `∂ψ/∂t = ε ψ − (1 + ∇²)² ψ + g ψ² − ψ³` (Swift &
/// Hohenberg 1977), whose square term, from the tension that differs between rising and sinking liquid,
/// selects hexagons. `n` points a side, `across` critical wavelengths wide, still outside of a round dish.
fn cells_pattern(n: usize, across: f64, drive: f64, time: f64, seed: u64) -> Vec<f64> {
    let wide = 2.0 * PI * across;
    let place = |q: usize| {
        (
            ((q % n) as f64 / n as f64 - 0.5) * wide,
            ((q / n) as f64 / n as f64 - 0.5) * wide,
        )
    };
    let rng = Rng::new(seed, 0xBE4A);
    let mut psi: Vec<f64> = (0..n * n)
        .map(|q| 0.4 * (rng.uniform_f64(q as u32, 0, 0) - 0.5))
        .collect();
    let still: Vec<f64> = (0..n * n)
        .map(|q| {
            let (x, y) = place(q);
            (((x.hypot(y) / (0.5 * wide)) - 0.90) / 0.04).clamp(0.0, 1.0)
        })
        .collect();
    let dt = 0.25;
    let decay: Vec<f64> = (0..n * n)
        .map(|q| {
            let k = |i: usize| {
                let i = if i > n / 2 {
                    i as f64 - n as f64
                } else {
                    i as f64
                };
                i / across
            };
            let k2 = k(q % n).powi(2) + k(q / n).powi(2);
            1.0 / (1.0 + dt * (1.0 - k2).powi(2))
        })
        .collect();
    for _ in 0..(time / dt) as usize {
        let mut a: Vec<Complex64> = psi
            .par_iter()
            .zip(&still)
            .map(|(&p, s)| {
                let e = drive - 3.0 * s;
                Complex64::new(p + dt * (e * p + 0.9 * p * p - p * p * p), 0.0)
            })
            .collect();
        fourier(&mut a, n, false);
        a.par_iter_mut()
            .zip(&decay)
            .for_each(|(a, d)| *a = Complex64::new(a.re * d, a.im * d));
        fourier(&mut a, n, true);
        psi = a.iter().map(|a| a.re).collect();
    }
    psi
}

fn cells(cx: &Cx) -> Result<Parts, String> {
    let deep = 1e-3 * cx.get("depth");
    // Critical wave number of Pearson (1958) for a layer with a free top: 1.99 / depth.
    let wave = 2.0 * PI * deep / 1.99;
    let r = 0.045;
    let n = 256usize;
    let wide = 2.0 * r / 0.92;
    let across = wide / wave;
    let psi = cells_pattern(
        n,
        across,
        0.06,
        160.0 + 2.0 * cx.time,
        cx.count("seed") as u64,
    );
    let sample = |x: f64, z: f64| {
        let q = |x: f64| ((x / wide + 0.5) * n as f64).clamp(0.0, n as f64 - 1.001);
        let (a, b) = (q(x), q(z));
        let (i, j) = (a as usize, b as usize);
        let (s, t) = (a - i as f64, b - j as f64);
        let p = |i: usize, j: usize| psi[j * n + i];
        (p(i, j) * (1.0 - s) + p(i + 1, j) * s) * (1.0 - t)
            + (p(i, j + 1) * (1.0 - s) + p(i + 1, j + 1) * s) * t
    };
    let level = 0.004 + deep;
    // Flakes of aluminium turn into the plane of the shear: flat, and bright from above, where the liquid
    // runs sideways, on edge and dark where it rises (middle) and sinks (edge of a cell).
    let e = 0.08 * wave;
    let k = 2.0 * PI / wave;
    let shine = |p: V| {
        let gx = (sample(p.x + e, p.z) - sample(p.x - e, p.z)) / (2.0 * e * k);
        let gz = (sample(p.x, p.z + e) - sample(p.x, p.z - e)) / (2.0 * e * k);
        let side = gx.hypot(gz);
        let up = 0.55 * sample(p.x, p.z).abs();
        let flat = side / (side + up + 0.06);
        let grit = 0.10 * noise(3, p * 2600.0, 2);
        (0.08 + 0.86 * flat * flat + grit).clamp(0.0, 0.999)
    };
    // The top bulges by some micrometres: down over the rising middle of a thin layer (Bénard 1900).
    let top = Surf::grid(720, 230, true, |a, b| {
        let q = r * (1.0 - b);
        let (s, c) = (2.0 * PI * a).sin_cos();
        let (x, z) = (q * c, -q * s);
        let creep = 0.9e-3 * (-(r - q) / 1.2e-3).exp();
        v(x, level - 1.2e-5 * sample(x, z) + creep, z)
    });
    let mut parts = Vec::new();
    painted(&mut parts, &top, 18, shine, |t| {
        let c = [0.60, 0.585, 0.55].map(|x| 0.012 + (x - 0.012) * t);
        coat(rgb::reflectance(c), "water", Vec::new(), 0.0)
    })?;
    let dish = Surf::lathe(
        &[
            (0.0, 0.0),
            (r + 0.003, 0.0),
            (r + 0.004, 0.001),
            (r + 0.004, 0.013),
            (r + 0.003, 0.014),
            (r + 0.001, 0.014),
            (r, 0.013),
            (r, 0.004),
            (0.0, 0.004),
        ],
        200,
    );
    parts.push(dish.with(metal("Cu", 0.22)?)?);
    Ok(parts.into())
}

fn tears(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    // Wine of 14 % alcohol: tension 0.046 N/m, density 985 kg/m³ (unverified).
    let (tension, density) = (0.046, 985.0);
    let length = (tension / (density * g)).sqrt();
    // Bowl of the glass: radius of the inside against the height.
    let stem = 0.085;
    let bowl = |y: f64| {
        // From the bottom of the bowl (0) to the mouth (0.095).
        let q = (y / 0.095).clamp(0.0, 1.0);
        0.0405 * (1.0 - (1.0 - (q / 0.42).min(1.0)).powi(2)).max(0.0).sqrt()
            - 0.0105 * ((q - 0.42).max(0.0) / 0.58).powf(1.7)
    };
    let wall = 0.0011;
    let fill = 0.034;
    let high = 0.095;
    let mut outline = vec![
        (0.0, 0.0),
        (0.036, 0.0),
        (0.0365, 0.0008),
        (0.034, 0.0018),
        (0.012, 0.0042),
        (0.0050, 0.010),
        (0.0040, 0.020),
        (0.0040, 0.060),
        (0.0052, stem - 0.009),
        (0.010, stem - 0.0045),
    ];
    for i in 8..=100 {
        let y = high * f64::from(i) / 100.0;
        outline.push((
            bowl(y) + wall,
            stem + y - wall * (1.0 - f64::from(i) / 100.0),
        ));
    }
    outline.push((bowl(high) + 0.5 * wall, stem + high + 0.45 * wall));
    for i in (0..=100).rev() {
        let y = high * (f64::from(i) / 100.0).powf(1.5);
        outline.push((if i == 0 { 0.0 } else { bowl(y) }, stem + y));
    }
    let glass = Surf::lathe(&outline, 240);
    let gap = 2.5e-5;
    // The film is pulled up by the tension that alcohol loses on it; its climb stops at a ridge, whose
    // weight breaks it into tears as far apart as the fastest wave of a hanging film, 2π √2 l.
    let climb = 1e-3 * cx.get("climb");
    let spacing = 2.0 * PI * 2f64.sqrt() * length;
    let around = 2.0 * PI * bowl(fill + climb);
    let count = (around / spacing).round().max(3.0);
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7EA2);
    struct Tear {
        angle: f64,
        /// How far the head has come down, m.
        run: f64,
        head: f64,
    }
    let period = 9.0;
    let list: Vec<Tear> = (0..count as u32)
        .map(|i| {
            let u = |k| rng.uniform_f64(i, 0, k);
            let phase = (cx.time / period + u(0)).fract();
            // A tear hangs and grows, then runs down ever faster.
            let run = climb * (0.10 + 0.92 * phase.powf(2.2));
            Tear {
                angle: 2.0 * PI * (f64::from(i) + 0.55 * (u(1) - 0.5)) / count,
                run,
                head: length * (0.55 + 0.35 * phase + 0.2 * u(2)),
            }
        })
        .collect();
    let ridge =
        |a: f64| fill + climb * (1.0 + 0.05 * noise(seed, v(3.0 * a.cos(), 3.0 * a.sin(), 0.0), 3));
    // Thickness of the liquid on the wall at the angle `a` and the height `y`.
    let thick = |a: f64, y: f64| {
        let r = bowl(y);
        let top = ridge(a);
        let mut t = 2.2e-5;
        let bead = 0.42 * length;
        let d = y - top;
        let high = 0.30 * length;
        t = f64::max(t, high * (1.0 - (d / bead).powi(2)).max(0.0));
        for k in &list {
            let mut turn = (a - k.angle).rem_euclid(2.0 * PI);
            if turn > PI {
                turn -= 2.0 * PI;
            }
            let x = turn * r;
            if x.abs() > 3.5 * k.head {
                continue;
            }
            let s = top - y;
            // Head: a drop held by the wall; behind it a neck that thins towards the ridge.
            let head = {
                let q = (x / k.head).powi(2)
                    + ((s - k.run) / (k.head * if s > k.run { 1.0 } else { 1.9 })).powi(2);
                0.52 * k.head * (1.0 - q).max(0.0).sqrt()
            };
            let neck = if s > -0.3 * bead && s < k.run {
                let q = s / k.run;
                let w = k.head * (0.85 - 1.05 * q + 0.95 * q * q).max(0.25);
                0.34 * w * (1.0 - (x / w).powi(2)).max(0.0).sqrt()
            } else {
                0.0
            };
            t = blend(t, head.max(neck), 0.10 * k.head);
        }
        if y > top + bead { 0.0 } else { t }
    };
    let creep = |r_in: f64| 1.6 * length * (-(r_in) / length).exp();
    let mut wine = vec![(0.0, stem + gap)];
    for i in 1..=60 {
        let y = fill * (f64::from(i) / 60.0).powf(1.5);
        wine.push((bowl(y) - gap, stem + y));
    }
    let r = bowl(fill);
    for i in 1..=24 {
        let d = 4.0 * length * (f64::from(i) / 24.0).powi(2);
        wine.push((r - gap - 2e-5 - d, stem + fill + creep(d) - creep(0.0)));
    }
    let sink = creep(4.0 * length) - creep(0.0);
    wine.push((0.0, stem + fill + sink));
    let red = tint([0.42, 0.012, 0.03], 0.02);
    let wine = Surf::lathe(&wine, 200);
    let (y0, y1) = (fill - 0.0006, fill + climb * 1.12);
    let (na, ny) = (1500usize, 220usize);
    let mut film = Surf::grid(na, ny, true, |a, b| {
        let a = 2.0 * PI * a;
        let y = y0 + (y1 - y0) * b;
        let r = bowl(y) - gap - thick(a, y).max(1e-6);
        v(r * a.cos(), stem + y, r * a.sin())
    });
    film.add(Surf::grid(na, ny, true, |a, b| {
        let a = -2.0 * PI * a;
        let y = y0 + (y1 - y0) * b;
        let r = bowl(y) - gap;
        v(r * a.cos(), stem + y, r * a.sin())
    }));
    Ok(vec![
        glass.round(plain_glass()?)?,
        wine.round(super::tools::liquid(1.345, red)?)?,
        film.round(super::tools::liquid(1.345, |_| 0.0)?)?,
        super::tools::light_pad(v(-0.11, 0.0, -0.17), v(0.09, 0.26, -0.162))?,
    ]
    .into())
}

/// Coffee left by a drop whose edge is held, after the share `dry` of its drying time: grains per area over
/// the mean, at the radii `(i + ½)/n`, and the share of them in the ring.
///
/// The liquid leaves fastest at the edge, `J ∝ (1 − x²)^(−λ)`; to keep the edge in place, liquid runs outwards
/// and takes the grains along (Deegan et al. 1997, *Nature* 389, 827).
fn left_over(n: usize, lambda: f64, dry: f64) -> Result<(Vec<f64>, f64), String> {
    let nodes = 400;
    // Flux with the mean 1 over the disc, and its integral ∫₀ˣ J 2x dx.
    let step = 1.0 / nodes as f64;
    let mut inside = vec![0.0];
    for i in 0..nodes {
        let x = (i as f64 + 0.5) * step;
        let j = evaporation_flux(1.0 - lambda, 1.0, x, lambda).map_err(text)?;
        inside.push(inside[i] + 2.0 * x * step * j);
    }
    let whole = inside[nodes];
    // Cap `h = 2 (1 − x²)(1 − t)`, with the volume 1 per area at the start. Balance of the volume within x:
    // the flow outwards `2 x h u` is what the cap within x loses, `1 − (1 − x²)²`, less what evaporates there.
    let speed = |x: f64, t: f64| {
        let q = x / step;
        let i = (q as usize).min(nodes - 1);
        let out = (inside[i] + (inside[i + 1] - inside[i]) * (q - i as f64)) / whole;
        let sunk = 1.0 - (1.0 - x * x).powi(2);
        ((sunk - out) / (2.0 * x * 2.0 * (1.0 - x * x) * (1.0 - t))).max(0.0)
    };
    let mut density = vec![0.0; n];
    let mut ring = 0.0;
    let grains = 6 * n;
    for k in 0..grains {
        let mut x = ((k as f64 + 0.5) / grains as f64).sqrt();
        // Grains lie as the cap is deep: weight `2 (1 − x²)`.
        let weight = 2.0 * (1.0 - x * x) / grains as f64;
        let steps = 500;
        for s in 0..steps {
            // Finer steps towards the end, when the flow becomes fast.
            let t0 = dry * (1.0 - (1.0 - f64::from(s) / f64::from(steps)).powi(2));
            let t1 = dry * (1.0 - (1.0 - f64::from(s + 1) / f64::from(steps)).powi(2));
            x += speed(x, t0.min(0.9999)) * (t1 - t0);
            if x >= 0.985 {
                x = 1.0;
                break;
            }
        }
        if x >= 1.0 {
            ring += weight;
        } else {
            let i = ((x * n as f64) as usize).min(n - 1);
            let (a, b) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
            density[i] += weight / (b * b - a * a);
        }
    }
    Ok((density, ring))
}

fn stain(cx: &Cx) -> Result<Parts, String> {
    let lambda = cx.si("fluid.drops_and_spray.coffee_lambda")?;
    let dry = (cx.time / (60.0 * cx.get("drying"))).clamp(0.0, 1.0);
    let n = 60;
    let (inner, ring) = left_over(n, lambda, dry)?;
    // Coffee holds about 1.2 % solids; spread out, a drop leaves this optical depth in the blue (by eye).
    let strength = cx.get("strength");
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xC0FF);
    let y = 3.2e-4;
    let mut sheets = Surf::default();
    let mut tones: Vec<(usize, Vec<f64>)> = Vec::new();
    let mut add = |place: (f64, f64), size: f64, band: Option<f64>, k: u64| {
        // A drop, or with `band` the wet ring under a cup, whose section is a drop of that half width.
        // Cells of about a tenth of a millimetre.
        let na = ((2.0 * PI * size / 1.4e-4) as usize).clamp(120, 1500);
        let nr = ((size.min(4.0 * band.unwrap_or(size)) / 0.9e-4) as usize).clamp(40, 110);
        let uneven = |a: f64| {
            let u = v(1.3 * a.cos(), 1.3 * a.sin(), 0.0);
            1.0 + if band.is_some() { 0.006 } else { 0.10 } * noise(k, u, 4)
        };
        let begin = sheets.v.len();
        let mut tone = Vec::with_capacity(na * (nr + 1));
        // Width of the ring: some per cent of the radius, wider in small drops.
        let edge = 0.02 + 0.00012 / size.min(band.unwrap_or(size));
        let across = |x: f64| {
            // Optical depth at the distance x (1 at the pinned edge).
            if x >= 1.0 {
                return 0.0;
            }
            let q = x * n as f64 - 0.5;
            let i = (q.max(0.0) as usize).min(n - 1);
            let j = (i + 1).min(n - 1);
            let mid = inner[i] + (inner[j] - inner[i]) * (q - i as f64).clamp(0.0, 1.0);
            let d = (1.0 - x) / edge;
            // The ring falls off inwards, sharply outwards.
            mid * 0.5 + ring / (2.0 * edge) * (d / 0.18).min(1.0) * (-d).exp() * 1.1
        };
        let grid = Surf::grid(na, nr, true, |a, b| {
            let a = 2.0 * PI * a;
            let r = match band {
                None => size * uneven(a) * 1.01 * (1.0 - b.powf(1.8)),
                Some(w) => size * uneven(a) + 1.02 * w * (1.0 - 2.0 * b),
            };
            v(place.0 + r * a.cos(), y, place.1 - r * a.sin())
        });
        for p in &grid.v {
            let (x, z) = (p.x - place.0, place.1 - p.z);
            let a = z.atan2(x);
            let r = x.hypot(z);
            let speck = 1.0 + 0.35 * noise(k + 9, *p * 1900.0, 3);
            let t = match band {
                None => across(r / (size * uneven(a))),
                Some(w) => {
                    // The ring is broken where the cup did not touch.
                    let there = (0.9 + 1.5 * noise(k + 5, v(1.1 * a.cos(), 1.1 * a.sin(), 0.0), 3))
                        .clamp(0.0, 1.0);
                    across((r - size * uneven(a)).abs() / w) * there
                }
            };
            tone.push(strength * t * speck);
        }
        sheets.add(grid);
        tones.push((begin, tone));
    };
    let mut placed: Vec<(f64, f64, f64)> = vec![(0.012, 0.004, 0.041)];
    add((0.012, 0.004), 0.036, Some(0.0024), seed + 11);
    for i in 0..300u32 {
        if placed.len() > cx.count("drops") {
            break;
        }
        let u = |k| rng.uniform_f64(i, 0, k);
        let size = 0.0095 * (0.09f64).powf(u(0));
        let (x, z) = (0.17 * (u(1) - 0.5), 0.12 * (u(2) - 0.5));
        let free = placed.iter().all(|p| {
            let d = (p.0 - x).hypot(p.1 - z);
            // Drops may lie inside of the ring of the cup.
            if p.2 > 0.04 {
                (d - 0.036).abs() > 1.3 * size + 0.003
            } else {
                d > 1.2 * (size + p.2)
            }
        });
        if free {
            placed.push((x, z, size));
            add((x, z), size, None, seed + 20 + u64::from(i));
        }
    }
    // Light goes through the stain, is thrown back by the paper and goes through it again.
    let all: Vec<f64> = tones.into_iter().flat_map(|t| t.1).collect();
    let levels = 22usize;
    let most = 2.4f64;
    let mut split = vec![
        Surf {
            v: sheets.v.clone(),
            t: Vec::new()
        };
        levels
    ];
    for t in &sheets.t {
        let d = t.iter().map(|&i| all[i as usize]).sum::<f64>() / 3.0;
        let k = ((d / most).sqrt() * levels as f64) as usize;
        if d > 0.004 {
            split[k.min(levels - 1)].t.push(*t);
        }
    }
    let mut parts = Vec::new();
    for (k, s) in split.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        let d = most * ((k as f64 + 0.5) / levels as f64).powi(2);
        // Melanoidins: absorption that rises evenly towards the blue.
        let through = rgb::sampled(|l| (-0.5 * d * ((560.0 - l.value() * 1e9) / 95.0).exp()).exp());
        parts.push(s.with(sheet_of(SheetKind::Filter(through)))?);
    }
    let paper = Surf::cuboid(v(-0.105, 0.0, -0.1485), v(0.105, 1.2e-4, 0.1485));
    let mut paper = paper;
    paper.map(|p| v(p.z, p.y, p.x));
    parts.push(paper.with(stuff::leaf_of_paper([0.84, 0.82, 0.77], 861)?)?);
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const FINGERS: Phenomenon = Phenomenon {
    id: "viscous_fingers",
    label: "ガラス板の間の指模様",
    group: Group::Pattern,
    terms: &["PH-05-059", "PH-05-047"],
    about: "二枚のガラスの間の青いグリセリンに空気を押し込む。ダルシーの式と表面張力で境目を進めると、指が出て先が割れる。はじめの泡のゆがみは乱数。ガラスに残る薄い膜は扱わない",
    inputs: &[
        input("gap", "すきま", "mm", 0.5, 0.1, 2.0),
        input("viscosity", "液の粘り", "Pa s", 1.0, 0.05, 10.0),
        input("push", "空気の圧力", "Pa", 4000.0, 200.0, 20000.0),
        SEED,
    ],
    duration: Some(14.0),
    view: View::new([0.0, 0.33, 0.22], [0.0, 0.0, 0.008], 31.0, Light::Studio),
    build: fingers,
};

pub(super) const CELLS: Phenomenon = Phenomenon {
    id: "benard_cells",
    label: "温めた油の六角模様",
    group: Group::Pattern,
    terms: &["PH-05-061", "PH-05-058"],
    about: "下から温めた薄い油の対流。幅は表面張力で起こる対流の式（Pearson）、並びは Swift・Hohenberg の式で育てる。アルミの粉が流れの向きに寝て明暗になる。明暗の濃さは決めた値",
    inputs: &[input("depth", "油の深さ", "mm", 2.4, 1.2, 6.0), SEED],
    duration: Some(20.0),
    view: View::new(
        [0.0, 0.125, 0.095],
        [0.0, 0.005, 0.004],
        34.0,
        Light::Studio,
    ),
    build: cells,
};

pub(super) const TEARS: Phenomenon = Phenomenon {
    id: "wine_tears",
    label: "ワインの涙",
    group: Group::Water,
    terms: &["PH-05-063", "PH-05-061"],
    about: "酒の飛んだ膜が表面張力の差で壁を上り、へりの重さで滴になって流れ落ちる。滴の間隔は重さと表面張力の波長、上る高さと滴の形・落ちる速さは決めた値",
    inputs: &[input("climb", "膜が上る高さ", "mm", 24.0, 5.0, 40.0), SEED],
    duration: Some(9.0),
    view: View::new([0.03, 0.155, 0.20], [0.0, 0.136, 0.0], 17.0, Light::Studio),
    build: tears,
};

pub(super) const STAIN: Phenomenon = Phenomenon {
    id: "coffee_ring",
    label: "コーヒーの輪じみ",
    group: Group::Pattern,
    terms: &["PH-05-062", "PH-05-019"],
    about: "縁の止まった滴は縁ほど速く乾き、外向きの流れが粉を縁へ運ぶ。流れを解いて残る粉の量を求める。しみの位置と縁のゆがみは乱数、濃さは見た目で決めた値",
    inputs: &[
        input("drying", "乾くまで", "min", 20.0, 1.0, 120.0),
        input("strength", "濃さ", "1", 1.2, 0.02, 6.0),
        input("drops", "滴の数", "1", 16.0, 0.0, 60.0),
        SEED,
    ],
    duration: Some(2400.0),
    view: View::new([0.0, 0.20, 0.13], [0.0, 0.0, 0.006], 34.0, Light::Studio),
    build: stain,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// With much tension the bubble stays round and grows as Darcy's law says for a round one:
    /// `r dr/dt = M P / ln(R/r)`.
    #[test]
    fn a_round_bubble_grows_by_darcy() {
        let p = Plates {
            n: 120,
            cell: 1e-3,
            mobility: 2e-8,
            tension: 1.0,
            push: 4000.0,
        };
        let air = p.run(1.5, 1);
        let area: f64 = air.iter().sum::<f64>() * 1e-6;
        let r = (area / PI).sqrt();
        let (mut want, rim, dt) = (9e-3f64, 58e-3f64, 1e-4);
        for _ in 0..15_000 {
            // The tension lowers the pressure at the edge.
            want += dt * p.mobility * (p.push - p.tension / want) / (want * (rim / want).ln());
        }
        assert!((r / want - 1.0).abs() < 0.12, "{r} {want}");
    }

    #[test]
    fn the_transform_undoes_itself() {
        let n = 16;
        let start: Vec<Complex64> = (0..n * n)
            .map(|i| Complex64::new((i as f64 * 0.7).sin(), 0.0))
            .collect();
        let mut a = start.clone();
        fourier(&mut a, n, false);
        fourier(&mut a, n, true);
        assert!(
            a.iter()
                .zip(&start)
                .all(|(a, b)| (a.re - b.re).abs() < 1e-12)
        );
    }

    /// The pattern takes the critical wave length: the mean of |∇ψ|² over that of ψ² is k² = 1.
    #[test]
    fn cells_have_the_critical_width() {
        let (n, across) = (128, 8.0);
        let psi = cells_pattern(n, across, 0.06, 120.0, 1);
        let h = 2.0 * PI * across / n as f64;
        let (mut a, mut b, mut mean, mut count) = (0.0, 0.0, 0.0, 0.0);
        let inner = |q: usize| {
            let (i, j) = ((q % n) as f64 - 64.0, (q / n) as f64 - 64.0);
            i.hypot(j) < 40.0
        };
        for q in (0..n * n).filter(|&q| inner(q)) {
            mean += psi[q];
            count += 1.0;
        }
        mean /= count;
        for q in (0..n * n).filter(|&q| inner(q)) {
            let gx = (psi[q + 1] - psi[q - 1]) / (2.0 * h);
            let gy = (psi[q + n] - psi[q - n]) / (2.0 * h);
            a += gx * gx + gy * gy;
            b += (psi[q] - mean).powi(2);
        }
        assert!(
            (a / b).sqrt() > 0.85 && (a / b).sqrt() < 1.2,
            "{}",
            (a / b).sqrt()
        );
    }

    /// All grains are still there when the drop is dry, nearly all of them in the ring (Deegan et al. 1997).
    #[test]
    fn coffee_goes_to_the_edge() {
        let n = 40;
        let (inner, ring) = left_over(n, 0.5, 1.0).unwrap();
        let left: f64 = inner
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let (a, b) = (i as f64 / n as f64, (i + 1) as f64 / n as f64);
                d * (b * b - a * a)
            })
            .sum();
        assert!((left + ring - 1.0).abs() < 0.01, "{left} {ring}");
        assert!(ring > 0.8, "{ring}");
        assert!(left_over(n, 0.5, 0.3).unwrap().1 < 0.5 * ring);
    }
}
