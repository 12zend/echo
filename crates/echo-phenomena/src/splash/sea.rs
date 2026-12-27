//! A plunging wave and a fountain.

use std::f64::consts::PI;
use std::sync::OnceLock;

use echo_core::math::complex::Complex64;
use echo_core::rng::Rng;
use echo_fluid::drops_and_spray::schiller_naumann_cd;
use echo_light::geometry::HerdCopy;
use rayon::prelude::*;

use super::tools::{iso, painted, plain_water, text};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::{coat, matte};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Points along one wave of the length 2π.
const POINTS: usize = 256;

/// Steep wave on deep water that turns over, in units where its length is 2π and gravity is 1: particles of
/// the surface and their potential, moved with the exact equations without viscosity (Longuet-Higgins &
/// Cokelet 1976, *Proc. R. Soc. A* 350, 1).
///
/// The speed `u − iv` is an analytic function in the water. Its integral along the surface (Cauchy) gives the
/// part across the surface from that along it.
#[derive(Clone)]
pub(super) struct Surface {
    pub(super) x: Vec<f64>,
    pub(super) y: Vec<f64>,
    pub(super) phi: Vec<f64>,
    /// Last part across the surface: start of the next solution.
    across: Vec<f64>,
}

/// Derivative along the points of a periodic row: eighth-order differences.
fn along(f: &[f64]) -> Vec<f64> {
    let n = f.len();
    (0..n)
        .map(|i| {
            [(1, 4.0 / 5.0), (2, -1.0 / 5.0), (3, 4.0 / 105.0), (4, -1.0 / 280.0)]
                .iter()
                .map(|&(d, w)| w * (f[(i + d) % n] - f[(i + n - d) % n]))
                .sum()
        })
        .collect()
}

impl Surface {
    /// Sine wave of the steepness `a` that runs towards `+x`.
    pub(super) fn sine(a: f64) -> Self {
        let q = |i: usize| 2.0 * PI * i as f64 / POINTS as f64 - PI;
        // Speed of a wave of this height (Stokes): c² = 1 + a².
        let c = (1.0 + a * a).sqrt();
        Self {
            x: (0..POINTS).map(q).collect(),
            y: (0..POINTS).map(|i| a * q(i).cos()).collect(),
            phi: (0..POINTS)
                .map(|i| a * c * (a * q(i).cos()).exp() * q(i).sin())
                .collect(),
            across: vec![0.0; POINTS],
        }
    }

    /// Speeds of the particles; `across` is improved in place.
    pub(super) fn speeds(&mut self) -> Vec<(f64, f64)> {
        let n = POINTS;
        let step = 2.0 * PI / n as f64;
        let flat: Vec<f64> = (0..n).map(|i| self.x[i] - step * i as f64).collect();
        let dx: Vec<f64> = along(&flat).into_iter().map(|d| d + step).collect();
        let dy = along(&self.y);
        let da = along(&self.phi);
        let (x, y) = (&self.x, &self.y);
        // F = (u − iv) dz obeys F_i = (2i/π) z'_i Σ F_j ½ cot((z_j − z_i)/2) over every second point.
        // ½ cot((z_j − z_i)/2) = (i/2)(w_j + w_i)/(w_j − w_i) with w = exp(i z). The sums are too short to be
        // shared among processors.
        let w: Vec<Complex64> = (0..n)
            .map(|i| {
                let (s, c) = x[i].sin_cos();
                let e = (-y[i]).exp();
                Complex64::new(e * c, e * s)
            })
            .collect();
        let mut rows: Vec<[f64; 2]> = Vec::with_capacity(n * n / 2);
        for i in 0..n {
            for k in 0..n / 2 {
                let j = (i + 1 + 2 * k) % n;
                let (p, q) = (w[j] + w[i], w[j] - w[i]);
                let l = 0.5 / (q.re * q.re + q.im * q.im);
                // i (p / q) / 2
                let (cr, ci) = (-(p.im * q.re - p.re * q.im) * l, (p.re * q.re + p.im * q.im) * l);
                // z' · cot
                let (pr, pi) = (dx[i] * cr - dy[i] * ci, dx[i] * ci + dy[i] * cr);
                rows.push([-pi * 2.0 / PI, pr * 2.0 / PI]);
            }
        }
        let sum = |i: usize, f: &[f64], c: usize| -> f64 {
            rows[i * n / 2..(i + 1) * n / 2]
                .iter()
                .enumerate()
                .map(|(k, m)| m[c] * f[(i + 1 + 2 * k) % n])
                .sum()
        };
        let right: Vec<f64> = (0..n).map(|i| -sum(i, &da, 1)).collect();
        // (1 − M) b = right by stabilised bi-conjugate gradients, from the last solution.
        let apply = |f: &[f64]| -> Vec<f64> {
            (0..n).map(|i| f[i] - sum(i, f, 0)).collect()
        };
        let dot = |a: &[f64], b: &[f64]| -> f64 { a.iter().zip(b).map(|(a, b)| a * b).sum() };
        let mut b = self.across.clone();
        let start = apply(&b);
        let mut r: Vec<f64> = right.iter().zip(&start).map(|(a, b)| a - b).collect();
        let shadow = r.clone();
        let mut p = r.clone();
        let mut rho = dot(&shadow, &r);
        for _ in 0..80 {
            if dot(&r, &r).sqrt() < 1e-10 {
                break;
            }
            let v = apply(&p);
            let alpha = rho / dot(&shadow, &v);
            let s: Vec<f64> = r.iter().zip(&v).map(|(r, v)| r - alpha * v).collect();
            let t = apply(&s);
            let w = dot(&t, &s) / dot(&t, &t).max(1e-300);
            for i in 0..n {
                b[i] += alpha * p[i] + w * s[i];
                r[i] = s[i] - w * t[i];
            }
            let next = dot(&shadow, &r);
            let beta = next / rho * alpha / w;
            rho = next;
            for i in 0..n {
                p[i] = r[i] + beta * (p[i] - w * v[i]);
            }
        }
        self.across = b;
        (0..n)
            .map(|i| {
                let f = Complex64::new(da[i], -self.across[i]);
                let l = dx[i] * dx[i] + dy[i] * dy[i];
                // f / z'
                let (re, im) = (
                    (f.re * dx[i] + f.im * dy[i]) / l,
                    (f.im * dx[i] - f.re * dy[i]) / l,
                );
                (re, -im)
            })
            .collect()
    }

    fn moved(&self, u: &[(f64, f64)], y: &[f64], dt: f64) -> Self {
        let mut s = self.clone();
        for i in 0..POINTS {
            s.x[i] += dt * u[i].0;
            s.y[i] += dt * u[i].1;
            s.phi[i] += dt * (0.5 * (u[i].0.powi(2) + u[i].1.powi(2)) - y[i]);
        }
        s
    }

    /// One step of the fourth order.
    pub(super) fn step(&mut self, dt: f64) {
        let a = self.speeds();
        let mut s2 = self.moved(&a, &self.y, 0.5 * dt);
        let b = s2.speeds();
        let mut s3 = self.moved(&b, &s2.y, 0.5 * dt);
        let c = s3.speeds();
        let mut s4 = self.moved(&c, &s3.y, dt);
        let d = s4.speeds();
        for i in 0..POINTS {
            let mean = |f: &dyn Fn(usize) -> f64| (f(0) + 2.0 * f(1) + 2.0 * f(2) + f(3)) / 6.0;
            let u = [a[i], b[i], c[i], d[i]];
            let y = [self.y[i], s2.y[i], s3.y[i], s4.y[i]];
            self.x[i] += dt * mean(&|k| u[k].0);
            self.y[i] += dt * mean(&|k| u[k].1);
            self.phi[i] +=
                dt * mean(&|k| 0.5 * (u[k].0.powi(2) + u[k].1.powi(2)) - y[k]);
        }
    }

    /// Takes the zigzag out that grows between neighbours (the five-point formula of Longuet-Higgins &
    /// Cokelet).
    fn smooth(&mut self) {
        let n = POINTS;
        let step = 2.0 * PI / n as f64;
        let run = |f: &mut Vec<f64>, tilt: f64| {
            let g: Vec<f64> = (0..n).map(|i| f[i] - tilt * i as f64).collect();
            for i in 0..n {
                let at = |d: usize| g[(i + n + d - 2) % n];
                f[i] = (-at(0) + 4.0 * at(1) + 10.0 * at(2) + 4.0 * at(3) - at(4)) / 16.0
                    + tilt * i as f64;
            }
        };
        run(&mut self.x, step);
        run(&mut self.y, 0.0);
        run(&mut self.phi, 0.0);
    }

    /// Energy of a wave per crest length.
    #[cfg(test)]
    fn energy(&mut self) -> f64 {
        let _ = self.speeds();
        let step = 2.0 * PI / POINTS as f64;
        let flat: Vec<f64> = (0..POINTS).map(|i| self.x[i] - step * i as f64).collect();
        let dx: Vec<f64> = along(&flat).into_iter().map(|d| d + step).collect();
        (0..POINTS)
            .map(|i| 0.5 * self.phi[i] * self.across[i] + 0.5 * self.y[i].powi(2) * dx[i])
            .sum()
    }
}

/// Time between two kept shapes, in units of `1 / √(g k)`.
const KEPT: f64 = 0.05;

/// Shapes of the wave from the sine to shortly before its jet meets the water in front, and how many of them
/// come from the equations: when the tip gets thinner than the points are apart, the particles go on with
/// their last speeds and accelerations (in the jet that of free fall).
fn history() -> &'static (Vec<Surface>, usize) {
    static ALL: OnceLock<(Vec<Surface>, usize)> = OnceLock::new();
    ALL.get_or_init(|| {
        let mut s = Surface::sine(0.52);
        let mut all = vec![s.clone()];
        for _ in 0..400 {
            // Finer steps once particles in the jet crowd.
            let near = (0..POINTS - 1)
                .map(|i| (s.x[i + 1] - s.x[i]).hypot(s.y[i + 1] - s.y[i]))
                .fold(1.0, f64::min);
            let parts = (KEPT / (1.5 * near)).ceil().clamp(2.0, 30.0) as u32;
            for _ in 0..parts {
                s.step(KEPT / f64::from(parts));
                // The thin tip of the jet needs more of it than the rest.
                for _ in 0..if parts > 5 { 18 } else { 1 } {
                    s.smooth();
                }
            }
            if !s.x.iter().chain(&s.y).all(|x| x.is_finite()) || landed(&s) {
                break;
            }
            all.push(s.clone());
        }
        // The very last shapes already feel the end of the solution.
        all.truncate(all.len() - 1);
        let solved = all.len();
        let (a, b, c) = (&all[solved - 5], &all[solved - 3], &all[solved - 1]);
        let gap = 2.0 * KEPT;
        let motion = |f: fn(&Surface) -> &Vec<f64>| -> Vec<[f64; 3]> {
            let (a, b, c) = (f(a), f(b), f(c));
            let mut pull: Vec<f64> = (0..POINTS)
                .map(|i| (a[i] - 2.0 * b[i] + c[i]) / (gap * gap))
                .collect();
            for _ in 0..10 {
                pull = (0..POINTS)
                    .map(|i| {
                        0.25 * (pull[(i + POINTS - 1) % POINTS] + pull[(i + 1) % POINTS])
                            + 0.5 * pull[i]
                    })
                    .collect();
            }
            (0..POINTS)
                .map(|i| [c[i], (c[i] - b[i]) / gap + 0.5 * gap * pull[i], pull[i]])
                .collect()
        };
        let (mut x, mut y) = (motion(|s| &s.x), motion(|s| &s.y));
        for (x, y) in x.iter_mut().zip(&mut y) {
            // The face is pushed up by the pressure in front of it, which cannot last: only the pull down
            // goes on.
            let share = (-y[2]).clamp(0.0, 1.0);
            x[2] *= share;
            y[2] *= share;
        }
        for k in 1..4 {
            let t = KEPT * f64::from(k);
            let at = |m: &[[f64; 3]]| -> Vec<f64> {
                m.iter().map(|m| m[0] + t * (m[1] + 0.5 * t * m[2])).collect()
            };
            let mut next = all[solved - 1].clone();
            (next.x, next.y) = (at(&x), at(&y));
            let end = landed(&next);
            all.push(next);
            if end {
                break;
            }
        }
        (all, solved)
    })
}

/// Whether the tip of the jet has reached the face below it.
fn landed(s: &Surface) -> bool {
    let n = POINTS;
    let x = |i: usize| s.x[i % n] + 2.0 * PI * (i / n) as f64;
    let y = |i: usize| s.y[i % n];
    let crest = (0..n).max_by(|&a, &b| y(a).total_cmp(&y(b))).unwrap_or(0);
    // Forwards along the surface: over the crest to the tip, back under the jet, and out along the face.
    let end = crest + n;
    let Some(tip) = (crest..end).find(|&i| x(i + 1) < x(i)) else {
        return false;
    };
    let back = (tip..end).find(|&i| x(i + 1) > x(i)).unwrap_or(end);
    (back..end)
        .find(|&i| x(i) >= x(tip))
        .is_some_and(|i| y(tip) - y(i) < 0.05)
}

fn breaking(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let (all, solved) = history();
    let last = (all.len() - 1) as f64;
    let tall = cx.get("height");
    // Height of the crest above the trough when the jet forms, in units of the wave.
    let ready = &all[solved - 1];
    let range = |f: &[f64]| {
        f.iter().copied().fold(f64::MIN, f64::max) - f.iter().copied().fold(f64::MAX, f64::min)
    };
    let scale = tall / range(&ready.y);
    let unit = (scale / g).sqrt();
    let seed = cx.count("seed") as u64;
    let peel = cx.get("peel");
    // The wave breaks first at one end and the break runs along the crest: each section is at its own time.
    let age = |z: f64| {
        let wander = 0.10 * tall * noise(seed, v(z / (2.5 * tall), 0.0, 0.0), 3);
        last - 2.0 + (cx.time - (z + wander) / peel) / unit / KEPT
    };
    let front = {
        // Place of the crest in the frame that moves along.
        let i = (0..POINTS).max_by(|&a, &b| ready.y[a].total_cmp(&ready.y[b])).unwrap_or(0);
        i as f64
    };
    // Position of the point `s` (in points, whole waves on both sides) at the section `z`.
    let point = |s: f64, z: f64| {
        let wave = (s / POINTS as f64).floor();
        let q = s - wave * POINTS as f64;
        // Waves behind are not steep yet; the water ahead is calmer still.
        let far = ((s - front) / POINTS as f64).abs() - 0.5;
        let calm = (far.max(0.0) / 0.5).min(1.0);
        let t = age(z).clamp(0.0, last);
        let t = t * (1.0 - calm * calm * (3.0 - 2.0 * calm));
        let k = (t as usize).min(all.len() - 2);
        let part = t - k as f64;
        let i = (q as usize).min(POINTS - 1);
        let f = q - i as f64;
        let get = |s: &Surface| {
            let j = (i + 1) % POINTS;
            let turn = if i + 1 == POINTS { 2.0 * PI } else { 0.0 };
            (
                s.x[i] * (1.0 - f) + (s.x[j] + turn) * f,
                s.y[i] * (1.0 - f) + s.y[j] * f,
            )
        };
        let (a, b) = (get(&all[k]), get(&all[k + 1]));
        let x = a.0 + (b.0 - a.0) * part + 2.0 * PI * wave;
        let y = a.1 + (b.1 - a.1) * part;
        // The crest travels with about c = 1.1; keep it in view.
        let gone = 1.1 * (t - (solved - 1) as f64) * KEPT + ready.x[front as usize];
        (scale * (x - gone), scale * y)
    };
    // Sections past the end of the calculation have closed: white water rolls on where the jet went in.
    let since = |z: f64| ((age(z) - last) * KEPT * unit).max(0.0);
    let (z0, z1) = (-5.0 * tall, 17.0 * tall);
    let (ns, nz) = (640usize, 820usize);
    let index = |u: f64| {
        // More points around the crest.
        let q = 2.0 * u - 1.0;
        front + POINTS as f64 * (0.42 * q + 0.72 * q.powi(3))
    };
    let mut sheet = Surf::grid(ns, nz, false, |u, w| v(u, 0.0, w));
    let level = -scale * ready.y.iter().copied().fold(f64::MAX, f64::min);
    sheet.v.par_iter_mut().for_each(|p| {
        let z = z1 + (z0 - z1) * p.z;
        let (x, y) = point(index(p.x), z);
        // Wind ripples and the streaks that the rising face draws out of them.
        let small = 0.004 * tall * noise(seed + 1, v(x * 2.2, y * 0.5, z * 1.3) * (4.0 / tall), 4);
        let streak = 0.006 * tall * noise(seed + 2, v(index(p.x) * 0.02, 0.0, z * 5.0 / tall), 3);
        // Where the jet has gone in, the crest falls after it and spreads.
        let old = since(z);
        let sunk = 1.0 - 0.72 * (old / (1.1 * (tall / g).sqrt())).min(1.0);
        *p = v(x + streak, (y + level) * sunk + small, z);
    });
    // Light that has gone through the crest: the water in it is thin. Way through along the level line.
    let thin: Vec<f64> = {
        let cols = ns + 1;
        let v_ = &sheet.v;
        (0..v_.len())
            .into_par_iter()
            .map(|k| {
                let (row, i) = (k / cols, k % cols);
                let p = v_[k];
                let mut best = 1e9f64;
                for j in 0..ns {
                    let (a, b) = (v_[row * cols + j], v_[row * cols + j + 1]);
                    if (a.y - p.y) * (b.y - p.y) < 0.0 && j.abs_diff(i) > 2 {
                        let x = a.x + (b.x - a.x) * (p.y - a.y) / (b.y - a.y);
                        best = best.min((x - p.x).abs());
                    }
                }
                best
            })
            .collect()
    };
    let tone_at =
        |t: &[u32; 3]| t.iter().map(|&i| thin[i as usize].min(50.0)).sum::<f64>() / 3.0;
    // Sorted by the way of the light; foam where the jet has churned the water.
    let levels = 14usize;
    let mut split = vec![Surf { v: sheet.v.clone(), t: Vec::new() }; levels + 1];
    let kind = |t: &[u32; 3]| {
        let c = t
            .iter()
            .fold(v(0.0, 0.0, 0.0), |m, &i| m + sheet.v[i as usize])
            * (1.0 / 3.0);
        let old = since(c.z);
        // Foam streaks behind the crest and lace on the face that has been drawn up from older waves.
        let lace = noise(seed + 5, v(c.x * 0.9, c.y * 0.5, c.z * 1.6) * (2.0 / tall), 5);
        let web = noise(seed + 6, v(c.x, c.y, 0.6 * c.z) * (6.0 / tall), 4).abs();
        let back = c.x < -0.4 * tall && c.x > -5.0 * tall;
        // The churned part has a ragged edge and thins out behind the crest.
        let churned = 1.2 * lace + 1.1 * (old / 0.16).min(1.0)
            - if c.x < -0.7 * tall { 0.9 } else { 0.45 };
        let white = old > 0.0 && c.x > -2.8 * tall && c.x < 2.4 * tall && churned > 0.0
            || back && lace > 0.05 && web < 0.05
            || lace > 0.34 && web < 0.03;
        if white {
            levels
        } else {
            let share = (-tone_at(t) / (0.30 * tall.max(0.5))).exp();
            ((share * levels as f64) as usize).min(levels - 1)
        }
    };
    let kinds: Vec<usize> = sheet.t.par_iter().map(kind).collect();
    for (t, k) in sheet.t.iter().zip(kinds) {
        split[k].t.push(*t);
    }
    let mut parts = Vec::new();
    for (k, s) in split.into_iter().enumerate() {
        if s.t.is_empty() {
            continue;
        }
        parts.push(if k == levels {
            s.round(matte([0.80, 0.82, 0.83]))?
        } else {
            let t = (k as f64 + 0.5) / levels as f64;
            // Coastal water: dark blue-green from above, light green where the Sun shines through.
            let c = [
                0.010 + 0.10 * t * t,
                0.040 + 0.36 * t,
                0.052 + 0.27 * t,
            ];
            s.round(coat(rgb::reflectance(c), "water", Vec::new(), 0.015)?)?
        });
    }
    // Tip of the jet at each section, for the spray and the roller.
    let rows = 600usize;
    let tips: Vec<(f64, f64)> = (0..=rows)
        .into_par_iter()
        .map(|i| {
            let z = z0 + (z1 - z0) * i as f64 / rows as f64;
            (0..160)
                .map(|k| point(front - 14.0 + 0.5 * f64::from(k), z))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or((0.0, 0.0))
        })
        .collect();
    let tip = |z: f64| {
        let q = ((z - z0) / (z1 - z0)).clamp(0.0, 1.0) * rows as f64;
        tips[q.round() as usize]
    };
    let rng = Rng::new(seed, 0x5EA);
    let ball = shared(small_ball(6, 10), true)?;
    let mut drops = Vec::new();
    for i in 0..26_000u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let z = z0 + (z1 - z0) * u(0);
        let a = age(z);
        if a < last - 9.0 {
            continue;
        }
        let (x, y) = tip(z);
        let old = since(z);
        let r = 0.0035 * (0.25f64).powf(u(1)) * (tall / 2.0).sqrt() * 2.2;
        let p = if old == 0.0 {
            // Torn off the edge of the jet by the air.
            let near = u(2).powi(3);
            v(
                x + tall * (0.03 - 0.22 * near * u(3)),
                y + level + tall * (0.02 * (u(4) - 0.3) + 0.16 * near * u(5)),
                z,
            )
        } else {
            // Thrown up again where the jet went in, on free flight.
            let fly = (old * (0.4 + 0.6 * u(6))).min(1.1 * (2.0 * tall / g).sqrt() * (0.5 + u(8)));
            let up = (1.7 * g * tall).sqrt() * u(2).sqrt();
            let h = up * fly - 0.5 * g * fly * fly;
            if h < 0.0 {
                continue;
            }
            v(
                x + 0.35 * tall * (u(3) - 0.2) + 1.6 * fly * (u(4) - 0.2),
                0.35 * tall * u(7) + h,
                z + 1.5 * fly * (u(5) - 0.5),
            )
        };
        drops.push(HerdCopy {
            mesh: 0,
            rotation: upright(v(0.0, 1.0, 0.0), 0.0),
            scale: r,
            position: p,
        });
    }
    parts.push(herd(vec![ball], drops, matte([0.85, 0.87, 0.88])));
    // Roller of foam where the sections have closed.
    let first = (0..200)
        .map(|i| z0 + (z1 - z0) * f64::from(i) / 200.0)
        .take_while(|&z| since(z) > 0.0)
        .last();
    if let Some(end) = first {
        let h = tall / 34.0;
        let lo = v(-1.6 * tall, 0.0, z0);
        let hi = v(2.6 * tall, 1.25 * tall, end + 0.1 * tall);
        let roll = iso(lo, hi, h, |p| {
            let old = since(p.z);
            if old <= 0.0 {
                return -1.0;
            }
            let (x, _) = tip(p.z);
            let grow = (old / (0.35 * (tall / g).sqrt())).min(1.0);
            let q = v(p.x, p.y, p.z);
            let puff = 0.16 * noise(seed + 7, q * (2.6 / tall), 5)
                + 0.05 * noise(seed + 8, q * (13.0 / tall), 3);
            let high = tall * (0.16 + 0.42 * grow) * (-old * 0.30).exp();
            let wide = tall * (0.35 + 0.55 * grow);
            let c = (p.x - x + 0.10 * tall) / wide;
            // Steep front, long back.
            let c = if c > 0.0 { 1.5 * c } else { 0.75 * c };
            high * (1.0 - c * c) + tall * puff * grow - p.y
        });
        if !roll.t.is_empty() {
            parts.push(roll.round(matte([0.82, 0.84, 0.85]))?);
        }
    }
    // The sea beyond.
    let far = 3000.0;
    let (xa, xb) = (
        sheet.v.iter().map(|p| p.x).fold(f64::MAX, f64::min),
        sheet.v.iter().map(|p| p.x).fold(f64::MIN, f64::max),
    );
    let mut rest = Surf::default();
    let y = level - 0.25 * tall;
    for (a, b, c, d) in [
        (-far, xa + 0.6 * tall, -far, far),
        (xb - 0.6 * tall, far, -far, far),
        (xa, xb, -far, z0 + 0.1),
        (xa, xb, z1 - 0.1, far),
    ] {
        rest.add(Surf::grid(1, 1, false, |u, w| {
            v(a + (b - a) * u, y - 0.1 * tall, d + (c - d) * w)
        }));
    }
    parts.push(rest.with(coat(rgb::reflectance([0.012, 0.042, 0.055]), "water", Vec::new(), 0.17)?)?);
    Ok(parts.into())
}

fn small_ball(rows: usize, segments: usize) -> Surf {
    Surf::lathe(
        &(0..=rows)
            .map(|i| {
                let (s, c) = (PI * (i as f64 / rows as f64 - 0.5)).sin_cos();
                (if i % rows == 0 { 0.0 } else { c }, s)
            })
            .collect::<Vec<_>>(),
        segments,
    )
}

/// Path of a water drop of the radius `r` in still air from the speed `(vx, vy)`: `(time, x, y)`. Drag of a
/// ball, Schiller & Naumann.
fn flight(g: f64, r: f64, (mut vx, mut vy): (f64, f64)) -> Result<Vec<[f64; 3]>, String> {
    let dt = 0.01;
    let (mut x, mut y, mut t) = (0.0, 0.0, 0.0);
    let mut path = vec![[0.0, 0.0, 0.0]];
    while y >= 0.0 && t < 6.0 {
        let u = f64::hypot(vx, vy).max(1e-6);
        // Above Re = 800 the drag coefficient of a ball stays near 0.44 (Newton).
        let re = 1.2 * u * 2.0 * r / 1.81e-5;
        let cd = if re < 800.0 {
            schiller_naumann_cd(re).map_err(text)?
        } else {
            0.44
        };
        let k = 3.0 / 8.0 * cd * 1.2 / 998.0 * u / r;
        vx -= k * vx * dt;
        vy -= (g + k * vy) * dt;
        x += vx * dt;
        y += vy * dt;
        t += dt;
        path.push([t, x, y]);
    }
    Ok(path)
}

fn fountain(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xF0);
    let tall = cx.get("height");
    let spread_q = cx.si("fluid.drops_and_spray.spray_q")?;
    let basin = 2.6;
    let level = 0.42;
    let mouth = 0.012;
    // Jets: the tall one in the middle, a ring of low arcs around it.
    struct Jet {
        at: V,
        speed: f64,
        lean: f64,
        turn: f64,
        mouth: f64,
        drops: u32,
    }
    let mut jets = vec![Jet {
        at: v(0.0, level + 0.12, 0.0),
        speed: (2.0 * g * tall * 1.12).sqrt(),
        lean: 0.0,
        turn: 0.0,
        mouth,
        drops: 22_000,
    }];
    let ring = cx.count("arcs") as u32;
    for i in 0..ring {
        let a = 2.0 * PI * f64::from(i) / f64::from(ring);
        jets.push(Jet {
            at: v(1.75 * a.cos(), level + 0.05, 1.75 * a.sin()),
            speed: (2.0 * g * 0.42 * tall).sqrt(),
            // They cross the basin inwards.
            lean: 17f64.to_radians(),
            turn: a + PI,
            mouth: 0.005,
            drops: 2600,
        });
    }
    let mut water = Surf::default();
    let ball = shared(small_ball(8, 12), true)?;
    let mut copies = Vec::new();
    // Flights of a few sizes of drops for each speed, reused for all.
    let sizes: Vec<f64> = (0..7).map(|i| 0.0007 * 1.55f64.powi(i)).collect();
    for (n, j) in jets.iter().enumerate() {
        let (s, c) = j.lean.sin_cos();
        let dir = v(s * j.turn.cos(), c, s * j.turn.sin());
        let paths = sizes
            .par_iter()
            .map(|&r| flight(g, r, (j.speed * s, j.speed * c)))
            .collect::<Result<Vec<_>, _>>()?;
        // A turbulent jet holds together for some fifty widths, then breaks up from its surface inwards.
        let whole = 55.0 * 2.0 * j.mouth;
        let count = 60;
        let core: Vec<V> = (0..=count)
            .map(|i| {
                let t = whole / j.speed * f64::from(i) / f64::from(count);
                j.at + dir * (j.speed * t) - v(0.0, 0.5 * g * t * t, 0.0)
            })
            .collect();
        let mut body = Surf::tube(&core, 28, |i| {
            let q = i as f64 / f64::from(count);
            j.mouth * (1.0 - 0.75 * q * q)
        });
        let clock = cx.time * j.speed;
        body.map(|p| {
            let up = (p - j.at).dot(dir);
            let axis = j.at + dir * up;
            let rough = 0.42 * (up / whole).clamp(0.0, 1.0)
                * noise(seed + n as u64, (p - dir * clock) * (0.55 / j.mouth), 3);
            p + (p - axis) * rough
        });
        water.add(body);
        for i in 0..j.drops {
            let u = |k| rng.uniform_f64(i, 1 + n as u32, k);
            // Sizes after Rosin and Rammler around 3 mm; number of drops, so the large ones carry the water.
            let size = 0.0016 * (-(1.0 - 0.999 * u(0)).ln()).powf(1.0 / spread_q.max(1.2));
            let k = sizes
                .iter()
                .enumerate()
                .min_by(|a, b| {
                    (a.1 / size).ln().abs().total_cmp(&(b.1 / size).ln().abs())
                })
                .map_or(0, |x| x.0);
            let path = &paths[k];
            let life = path[path.len() - 1][0];
            let t = (u(1) + cx.time / life).fract() * life;
            let i0 = ((t / 0.01) as usize).min(path.len() - 1);
            let [_, x, y] = path[i0];
            let far = x.hypot(y);
            if far < 0.35 * whole && y < 0.5 * whole {
                continue;
            }
            // Turbulence of the jet at the mouth, about 3 % of its speed, spreads the drops with time.
            let gust = |k: u32| {
                let a: f64 = (0..4u32).map(|m| u(k + m) - 0.5).sum();
                a * 1.7
            };
            let w = (0.022 * j.speed * t).min(0.5 * tall);
            let p = j.at
                + v(x * j.turn.cos(), y, x * j.turn.sin())
                + v(w * gust(2), 0.35 * w * gust(6), w * gust(10));
            if p.y < level || p.x.hypot(p.z) > basin + 0.6 {
                continue;
            }
            copies.push(HerdCopy {
                mesh: 0,
                rotation: upright(v(0.0, 1.0, 0.0), 0.0),
                scale: size.clamp(0.0004, 0.006),
                position: p,
            });
        }
    }
    // Pool, rough from the falling drops.
    let pool = {
        let mut s = Surf::grid(420, 260, true, |a, b| {
            let r = basin * (1.0 - b);
            let (s, c) = (2.0 * PI * a).sin_cos();
            v(r * c, 0.0, -r * s)
        });
        s.v.par_iter_mut().for_each(|p| {
            let r = p.x.hypot(p.z);
            let hit = 0.35 + 1.1 * (-((r - 0.7) / 0.7).powi(2)).exp();
            let q = v(p.x, 1.3 * cx.time, p.z);
            p.y = level
                + 0.011 * hit * noise(seed + 50, q * 5.0, 3)
                + 0.006 * hit * noise(seed + 51, q * 21.0, 3);
        });
        s
    };
    let bed = rgb::reflectance([0.055, 0.11, 0.10]);
    let mut parts = vec![
        pool.round(coat(bed, "water", Vec::new(), 0.02)?)?,
        water.round(matte([0.70, 0.74, 0.76]))?,
        herd(vec![ball], copies, plain_water()?),
    ];
    // Foam around the places where the water comes down.
    let mut foam = Vec::new();
    let disc = Surf::grid(260, 120, true, |a, b| {
        let r = 1.6 * (1.0 - b);
        let (s, c) = (2.0 * PI * a).sin_cos();
        v(r * c, 0.0, -r * s)
    });
    let mut disc = disc;
    disc.v.par_iter_mut().for_each(|p| {
        let q = v(p.x, 1.3 * cx.time, p.z);
        p.y = level + 0.012 + 0.018 * noise(seed + 52, q * 9.0, 4);
    });
    painted(
        &mut foam,
        &disc,
        2,
        |p| {
            let r = p.x.hypot(p.z);
            let f = noise(seed + 53, v(p.x, 0.6 * cx.time, p.z) * 7.0, 5) + 0.42 - 0.62 * r;
            if f > 0.0 { 0.9 } else { 0.1 }
        },
        |_| Ok(matte([0.80, 0.83, 0.84])),
    )?;
    if foam.len() == 2 {
        parts.push(foam.remove(1));
    }
    // Basin and nozzle of limestone and bronze.
    let wall = Surf::lathe(
        &[
            (basin + 0.36, -0.05),
            (basin + 0.36, 0.10),
            (basin + 0.28, 0.13),
            (basin + 0.26, 0.42),
            (basin + 0.34, 0.47),
            (basin + 0.36, 0.50),
            (basin + 0.36, 0.55),
            (basin + 0.33, 0.58),
            (basin + 0.02, 0.58),
            (basin - 0.01, 0.55),
            (basin - 0.01, 0.20),
        ],
        240,
    );
    parts.push(wall.with(stuff::stone("rock_limestone", 871)?)?);
    let mut pipes = Surf::default();
    for j in &jets {
        let (s, c) = j.lean.sin_cos();
        let dir = v(s * j.turn.cos(), c, s * j.turn.sin());
        pipes.add(Surf::tube(
            &[j.at - dir * 0.35, j.at - dir * 0.05, j.at + dir * 0.004],
            24,
            |i| j.mouth * [2.4, 2.2, 1.25][i],
        ));
    }
    parts.push(pipes.round(crate::surfaces::metal("Cu", 0.35)?)?);
    Ok(parts.into())
}

const SEED: crate::Input = input("seed", "乱れの種", "1", 1.0, 0.0, 999.0);

pub(super) const BREAKING: Phenomenon = Phenomenon {
    id: "breaking_wave",
    label: "巻いて砕ける波",
    group: Group::Water,
    terms: &["PH-05-038", "PH-05-037"],
    about: "急な波が前に倒れ、筒になって落ちるまでを、粘りの無い水の運動の式で解く（二次元、深い水）。場所ごとに時刻をずらして横へ崩れていく形にする。落ちたあとの白い泡としぶきは乱数で作った形",
    inputs: &[
        input("height", "波の高さ", "m", 2.2, 0.3, 10.0),
        input("peel", "崩れが横へ進む速さ", "m/s", 13.0, 2.0, 30.0),
        SEED,
    ],
    duration: Some(1.6),
    view: View::new([3.3, 1.05, 16.6], [0.7, 1.0, 10.0], 40.0, Light::Sky(30.0, 35.0)),
    build: breaking,
};

pub(super) const FOUNTAIN: Phenomenon = Phenomenon {
    id: "fountain",
    label: "庭の噴水",
    group: Group::Water,
    terms: &["PH-05-053", "PH-05-043", "PH-05-041"],
    about: "口から出た太い水が揺れてちぎれ、滴になって落ちる。滴は大きさごとに空気の抵抗を受けて飛ぶ。大きさの分布は Rosin・Rammler の式。散らばりと水面の波は乱数",
    inputs: &[
        input("height", "真ん中の高さ", "m", 2.6, 0.5, 10.0),
        input("arcs", "まわりの噴き口の数", "1", 12.0, 0.0, 24.0),
        SEED,
    ],
    duration: Some(2.0),
    view: View::new([1.5, 1.75, 7.6], [0.0, 1.45, 0.0], 34.0, Light::Day(38.0, 250.0)),
    build: fountain,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// A small wave travels with the speed 1 (gravity 1, length 2π) and keeps its shape.
    #[test]
    fn small_waves_run_with_the_speed_of_airy() {
        let mut s = Surface::sine(0.02);
        for _ in 0..40 {
            s.step(0.05);
        }
        // After the time 2 the crest is at x = 2.
        let i = (0..POINTS).max_by(|&a, &b| s.y[a].total_cmp(&s.y[b])).unwrap();
        assert!((s.x[i] - 2.0).abs() < 0.06, "{}", s.x[i]);
        assert!((s.y[i] - 0.02).abs() < 4e-4, "{}", s.y[i]);
    }

    /// The steep wave keeps its energy until it turns over, and its jet hangs over the face.
    #[test]
    fn the_steep_wave_turns_over_and_keeps_its_energy() {
        let (all, solved) = history();
        let all = &all[..*solved];
        let first = all[0].clone().energy();
        let last = &all[all.len() - 1];
        let late = last.clone().energy();
        println!("{} shapes, energy {first} {late}", all.len());
        assert!((late / first - 1.0).abs() < 0.03, "{first} {late}");
        let over = (0..POINTS - 1).any(|i| last.x[i + 1] < last.x[i] - 1e-3);
        assert!(over && all.len() > 20 && all.len() < 400, "{}", all.len());
    }
}
