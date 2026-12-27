//! Thin things: tape that peels, paper that tears and crumples, plies that let go of each other.

use std::f64::consts::PI;

use echo_continuum::cloth::plastic::{elastic_springback_curvature, residual_curvature};
use echo_continuum::fracture_modes::interfaces::trouser_tear_energy_release;
use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_core::units::{Force, Length, Pressure, Quantity};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Material;
use echo_light::integrator::extended::grain::Grain;

use super::text;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain};
use crate::surfaces::matte;
use crate::{Cx, Parts, Placement, rgb, stuff};

/// Bending stiffness per width of masking tape, N m: 0.13 mm of crepe paper with a modulus of 0.6 GPa
/// (order of magnitude, unverified).
const TAPE: f64 = 0.6e9 * 0.13e-3 * 0.13e-3 * 0.13e-3 / 12.0;

/// Energy (J/m²) that a pull of `f` (N per m of width) at the angle `angle` sets free per area.
pub(super) fn released(f: f64, angle: f64) -> f64 {
    f * (1.0 - angle.cos())
}

/// Angle of a pulled strip above the table at the way `s` from the front: `tan((θ−φ)/4) = tan(θ/4) e^(−s/ℓ)`
/// with `ℓ = √(D/f)`, the solution of `D φ″ = −f sin(θ−φ)` that lies flat at the front.
pub(super) fn arm(s: f64, f: f64, angle: f64, stiff: f64) -> f64 {
    let l = (stiff / f).sqrt();
    angle - 4.0 * ((0.25 * angle).tan() * (-s / l).exp()).atan()
}

/// Paper-like face with fine relief.
fn paper(c: [f64; 3], rough: f64, size: f64, through: f64, seed: u32) -> Result<Material, String> {
    Kit {
        tones: vec![rgb::reflectance(c.map(|x| 0.84 * x)), rgb::reflectance(c)],
        tone: grain(
            0.55,
            (0.0, 1.0),
            vec![
                fractal([0.03; 3], 6, 0.35, seed),
                fractal([size; 3], 2, 0.25, seed + 1),
            ],
        ),
        index: 1.35,
        alpha: Grain::even(0.55),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([size; 3], 3, rough, seed + 2)],
        )),
        through,
        lying: false,
    }
    .made()
}

pub(super) fn peeling_tape(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7A9E);
    let f = 100.0 * cx.get("force") * cx.si("continuum.peel.force.scale")?;
    let angle = cx.get("angle").to_radians();
    let half = 0.5e-3 * cx.get("width");
    let g = released(f, angle);
    // Peel energy grows with the speed to the power 0.35 (Maugis & Barquins 1978 give about 0.6 for glass
    // on polyurethane and less for tapes; exponent unverified).
    let speed = 1e-3 * (g / cx.get("tack")).powf(1.0 / 0.35);
    let front = (0.004 - speed * cx.time).max(-0.12);
    let thick = 0.13e-3;
    let glue = 0.04e-3;
    // The front is not quite straight.
    let edge = |z: f64| front + 5.0e-4 * noise(seed, v(z * 260.0, front * 90.0, 0.0), 3);
    let lift = 0.20;
    let n = 900;
    let line = |z: f64| {
        let x0 = edge(z);
        let mut out = Vec::with_capacity(n + 1);
        let (mut x, mut y, mut s) = (x0, glue, 0.0f64);
        for i in 0..=n {
            // Steps grow away from the front.
            let next = lift * (i as f64 / n as f64).powi(3) + 1e-5 * i as f64;
            let ds = next - s;
            let phi = arm(s + 0.5 * ds, f, angle, TAPE);
            x -= phi.cos() * ds;
            y += phi.sin() * ds;
            s = next;
            out.push((x, y, phi));
        }
        out
    };
    // The free strip points to −x: the tape sticks on the side of +x.
    let across = 40;
    let mut outer = Surf::default();
    let mut inner = Surf::default();
    let tail = 60;
    let long = 0.16;
    for (s, off) in [(&mut outer, thick), (&mut inner, 0.0)] {
        let rows: Vec<Vec<V>> = (0..=across)
            .map(|j| {
                let z = half * (2.0 * f64::from(j) / f64::from(across) - 1.0);
                let l = line(z);
                let mut row: Vec<V> = (0..tail)
                    .rev()
                    .map(|i| {
                        let q = f64::from(i + 1) / f64::from(tail);
                        // It was put down by hand: a few bubbles stay under it.
                        let bump = 1.1e-4
                            * (noise(seed + 2, v(q * 9.0, z * 130.0, 0.0), 2) - 0.25).max(0.0)
                            * (q * 8.0).min(1.0);
                        v(l[0].0 + long * q.powf(1.6), glue + off + bump, z)
                    })
                    .collect();
                row.extend(
                    l.iter()
                        .map(|&(x, y, p)| v(x + off * p.sin(), y + off * p.cos(), z)),
                );
                row
            })
            .collect();
        let w = rows[0].len();
        s.v = rows.into_iter().flatten().collect();
        for j in 0..across as usize {
            for i in 0..w - 1 {
                let a = (j * w + i) as u32;
                let b = a + w as u32;
                if off > 0.0 {
                    s.push(a, a + 1, b + 1);
                    s.push(a, b + 1, b);
                } else {
                    s.push(a, b + 1, a + 1);
                    s.push(a, b, b + 1);
                }
            }
        }
    }
    // Strings of glue between the tape and the table, until they snap at a millimetre or so.
    let mut strings = Surf::default();
    for i in 0..(half * 2.0 / 7.0e-5) as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        let z = half * (2.0 * u(0) - 1.0) * 0.99;
        let l = line(z);
        let most = 3.0e-4 + 1.1e-3 * u(1) * u(2);
        let at = l.partition_point(|p| p.1 < most * u(3) + 1.2 * glue);
        let Some(&(x, y, _)) = l.get(at) else {
            continue;
        };
        let foot = v(edge(z) - (edge(z) - x) * 0.55, 0.0, z + 1e-4 * (u(4) - 0.5));
        let top = v(x, y, z);
        let r = 1.2e-5 + 3.0e-5 * u(5);
        let path: Vec<V> = (0..=8)
            .map(|k| foot + (top - foot) * (f64::from(k) / 8.0))
            .collect();
        strings.add(Surf::tube(&path, 6, |k| {
            let q = 2.0 * k as f64 / 8.0 - 1.0;
            r * (1.0 + 3.0 * q.powi(4))
        }));
    }
    Ok(vec![
        outer.round(paper([0.045, 0.2, 0.42], 5.0e-5, 0.0011, 0.1, 701)?)?,
        inner.round(paper([0.3, 0.42, 0.52], 1.2e-5, 0.0016, 0.1, 711)?)?,
        strings.round(matte([0.75, 0.74, 0.68]))?,
    ]
    .into())
}

/// Radius (m) to which the legs of a sheet of the width `b` bend while it is torn, from the force that the
/// tear needs: the leg turns by a right angle, `F = D b / (2 R²)`. Force (N) and radius.
pub(super) fn tear(tough: f64, t: f64, b: f64, e: f64) -> Result<(f64, f64), String> {
    // G = 2 F / t.
    let force = 0.5 * tough * t;
    let g = trouser_tear_energy_release(Force::new(force), Length::new(t)).map_err(text)?;
    debug_assert!((g.value() / tough - 1.0).abs() < 1e-9);
    let d = e * t.powi(3) / 12.0;
    Ok((force, (d * b / (2.0 * force)).sqrt()))
}

pub(super) fn torn_paper(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0x7EA2);
    let t = 1e-3 * cx.get("thickness");
    let tough =
        1e3 * cx.get("toughness") * cx.si("continuum.fracture_modes.tearing_toughness_scale")?;
    let (wide, long) = (0.075, 0.13);
    // Paper: 3 GPa and a yield stress of 30 MPa (usual orders, unverified).
    let e = 3.0e9 * cx.si("continuum.crease.modulus.scale")?;
    let yields = 30.0e6 * cx.si("continuum.crease.yield.scale")?;
    let (_, radius) = tear(tough, t, wide, e)?;
    let curl = residual_curvature(
        Quantity::new(1.0 / radius),
        Pressure::new(e),
        Pressure::new(yields),
        Length::new(t),
    )
    .value();
    // The way of the tear along z.
    let line = |z: f64| {
        let q = z / 0.035;
        0.0055 * noise(seed, v(q, 0.0, 0.0), 9) + 0.0016 * noise(seed + 1, v(q * 6.0, 0.0, 0.0), 6)
    };
    // The coloured face tears along another line than the core: white shows between them, on one half.
    let white = |z: f64| {
        let a = 0.5 + 0.9 * noise(seed + 3, v(z / 0.012, 0.0, 0.0), 6);
        2.6e-3 * a.clamp(0.02, 1.4)
    };
    let (mut face, mut core, mut under) = (Surf::default(), Surf::default(), Surf::default());
    let mut copies = Vec::new();
    let (nz, nx) = (900usize, 70usize);
    for side in [-1.0f64, 1.0] {
        let margin = |z: f64| {
            if side > 0.0 {
                white(z)
            } else {
                0.12 * white(z)
            }
        };
        // Lies on the table, turned a little, and curled where it was bent.
        let turn = 0.07 * side + 0.02;
        let shift = v(side * 0.0095, 0.0, side * 0.004);
        let pose = |x: f64, y: f64, z: f64| {
            let near = (-(x - line(z)).abs() / 0.03).exp();
            let k = curl * (0.25 + 0.75 * near) * 0.5;
            // The sheet touches the table near its middle.
            let up = 0.5 * k * (z - 0.012 * side).powi(2)
                + 0.0011 * near * (1.0 + noise(seed + 8, v(side * 5.0, z / 0.03, 0.0), 2));
            let (s, c) = turn.sin_cos();
            shift + v(x * c + z * s, y + up.min(0.035), -x * s + z * c)
        };
        let grid =
            |y: f64, from: &dyn Fn(f64) -> f64, to: &dyn Fn(f64) -> f64, n: usize, flip: bool| {
                let mut s = Surf::grid(nz, n, false, |u, w| {
                    let z = long * (u - 0.5);
                    let (a, b) = (from(z), to(z));
                    pose(a + (b - a) * w, y, z)
                });
                if flip {
                    s.t.iter_mut().for_each(|t| t.swap(1, 2));
                }
                s
            };
        let end = |_: f64| side * wide;
        let edge = |z: f64| line(z) + side * margin(z);
        // z × x points up.
        face.add(grid(t, &edge, &end, nx, side < 0.0));
        under.add(grid(0.0, &line, &end, nx, side > 0.0));
        // The bared core thins out to the tear.
        let m = 8;
        let mut bevel = Surf::grid(nz, m, false, |u, w| {
            let z = long * (u - 0.5);
            let x = line(z) + side * margin(z) * (1.0 - w);
            let rough = 0.12 * t * noise(seed + 4, v(x, 0.0, z) * 3500.0, 3);
            pose(x, t * (0.97 - 0.8 * w * w) + rough, z)
        });
        if side > 0.0 {
            bevel.t.iter_mut().for_each(|t| t.swap(1, 2));
        }
        core.add(bevel);
        // Fibres of the pulp stand out of the tear.
        for i in 0..5200u32 {
            let u = |k| rng.uniform_f64(i, if side > 0.0 { 1 } else { 2 }, k);
            let z = long * (u(0) - 0.5);
            let back = margin(z) * u(1) * u(1);
            let at = pose(line(z) + side * back, t * (0.3 + 0.6 * u(2)), z);
            let out = v(-side, 0.55 * (u(3) - 0.35), 2.2 * (u(4) - 0.5)).normalized();
            copies.push(HerdCopy {
                mesh: (u(5) * 8.0) as u32,
                rotation: upright(out, 2.0 * PI * u(6)),
                scale: 0.35 + 0.9 * u(7) * u(8),
                position: at - out * 1.5e-4,
            });
        }
    }
    let fibres = (0..8u64)
        .map(|k| {
            let path: Vec<V> = (0..=9)
                .map(|i| {
                    let q = f64::from(i) / 9.0;
                    let w = |s: u64| 3.0e-4 * q * noise(seed + 20 + k + s, v(2.2 * q, 0.0, 0.0), 2);
                    v(w(0), 1.3e-3 * q, w(50))
                })
                .collect();
            shared(
                Surf::tube(&path, 5, |i| 1.3e-5 * (1.0 - 0.05 * i as f64)),
                true,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let colour = ["red", "green", "blue"].map(|k| cx.get(k));
    let pulp = [0.82, 0.81, 0.77];
    Ok(vec![
        face.round(paper(colour, 6.0e-6, 6.0e-4, 0.0, 721)?)?,
        under.round(paper(pulp, 6.0e-6, 6.0e-4, 0.05, 725)?)?,
        core.round(paper(pulp, 3.0e-5, 2.5e-4, 0.1, 731)?)?,
        herd(fibres, copies, matte(pulp)),
    ]
    .into())
}

/// Sheet of points joined by lines that do not stretch.
pub(super) struct Sheet {
    pub(super) nx: usize,
    pub(super) p: Vec<V>,
    old: Vec<V>,
    /// Points, rest length and share of the correction per pass. The bends come last.
    lines: Vec<(u32, u32, f64, f64)>,
    bends: usize,
    pub(super) step: f64,
}

impl Sheet {
    pub(super) fn new(a: f64, b: f64, nx: usize, seed: u64) -> Self {
        let step = a / nx as f64;
        let nz = (b / step).round() as usize;
        let w = nx + 1;
        let p: Vec<V> = (0..w * (nz + 1))
            .map(|k| {
                let (x, z) = (
                    (k % w) as f64 * step - 0.5 * a,
                    (k / w) as f64 * step - 0.5 * b,
                );
                v(x, 0.012 * noise(seed, v(x, 0.0, z) * 22.0, 2), z)
            })
            .collect();
        let mut lines = Vec::new();
        let r2 = 2f64.sqrt();
        for j in 0..=nz {
            for i in 0..w {
                let k = (j * w + i) as u32;
                let row = w as u32;
                if i + 1 < w {
                    lines.push((k, k + 1, step, 1.0));
                }
                if j < nz {
                    lines.push((k, k + row, step, 1.0));
                }
                if i + 1 < w && j < nz {
                    lines.push((k, k + row + 1, r2 * step, 0.7));
                    lines.push((k + 1, k + row, r2 * step, 0.7));
                }
            }
        }
        let bends = lines.len();
        // Bends are felt over two and over five steps, so that the sheet keeps flat facets.
        for (reach, share) in [(2usize, 0.35), (5, 0.12)] {
            for j in 0..=nz {
                for i in 0..w {
                    let k = (j * w + i) as u32;
                    let rest = reach as f64 * step;
                    if i + reach < w {
                        lines.push((k, k + reach as u32, rest, share));
                    }
                    if j + reach <= nz {
                        lines.push((k, k + (reach * w) as u32, rest, share));
                    }
                }
            }
        }
        Self {
            nx,
            old: p.clone(),
            p,
            lines,
            bends,
            step,
        }
    }

    /// One step: points keep `keep` of their motion and fall by `fall`; then the lines, the neighbours and
    /// `limit` correct them. A bend beyond the angle `gives` stays.
    fn advance(&mut self, keep: f64, fall: f64, gives: f64, passes: usize, limit: impl Fn(V) -> V) {
        for (p, o) in self.p.iter_mut().zip(&mut self.old) {
            let d = (*p - *o) * keep;
            *o = *p;
            *p = *p + d - v(0.0, fall, 0.0);
        }
        for pass in 0..passes {
            for &(a, b, rest, share) in &self.lines {
                let d = self.p[b as usize] - self.p[a as usize];
                let l = d.norm().max(1e-12);
                let c = d * (0.5 * share * (l - rest) / l);
                self.p[a as usize] = self.p[a as usize] + c;
                self.p[b as usize] = self.p[b as usize] - c;
            }
            if pass % 3 == 0 {
                self.part();
            }
            self.p.iter_mut().for_each(|p| *p = limit(*p));
        }
        // The distance over two pieces of the length h is 2 h cos(θ/2) for a fold by θ.
        let w = self.nx as u32 + 1;
        for l in &mut self.lines[self.bends..] {
            let far = l.1 - l.0;
            let h = 0.5 * self.step * f64::from(if far < w { far } else { far / w });
            let now = (self.p[l.1 as usize] - self.p[l.0 as usize]).norm();
            let angle = |d: f64| 2.0 * (d / (2.0 * h)).clamp(0.0, 1.0).acos();
            let (fold, rest) = (angle(now), angle(l.2));
            if fold > rest + gives {
                l.2 = 2.0 * h * (0.5 * (fold - gives)).cos();
            }
        }
    }

    /// Keeps points that are no neighbours in the sheet apart.
    fn part(&mut self) {
        let near = 0.82 * self.step;
        let key = |p: V| [p.x, p.y, p.z].map(|x| (x / near).floor() as i32);
        let size = 1usize << 15;
        let slot = |k: [i32; 3]| {
            (k[0].wrapping_mul(73_856_093)
                ^ k[1].wrapping_mul(19_349_663)
                ^ k[2].wrapping_mul(83_492_791)) as usize
                & (size - 1)
        };
        let mut start = vec![0u32; size + 1];
        let slots: Vec<usize> = self.p.iter().map(|p| slot(key(*p))).collect();
        slots.iter().for_each(|&s| start[s + 1] += 1);
        for i in 0..size {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; self.p.len()];
        for (i, &s) in slots.iter().enumerate() {
            items[fill[s] as usize] = i as u32;
            fill[s] += 1;
        }
        let w = self.nx as i64 + 1;
        for i in 0..self.p.len() {
            let c = key(self.p[i]);
            for d in 0..27 {
                let s = slot([c[0] + d % 3 - 1, c[1] + d / 3 % 3 - 1, c[2] + d / 9 - 1]);
                for &j in &items[start[s] as usize..start[s + 1] as usize] {
                    let j = j as usize;
                    if j <= i {
                        continue;
                    }
                    let d = self.p[j] - self.p[i];
                    let l = d.norm();
                    if l >= near || l < 1e-12 {
                        continue;
                    }
                    let (a, b) = (i as i64, j as i64);
                    if (a % w - b % w).abs() <= 1 && (a / w - b / w).abs() <= 1 {
                        continue;
                    }
                    let c = d * (0.5 * (near - l) / l);
                    self.p[i] = self.p[i] - c;
                    self.p[j] = self.p[j] + c;
                }
            }
        }
    }

    /// Smooth surface (cubic B-spline) led by the points, with `k` steps between two of them. A crease gets
    /// a radius of about one step of the net and runs on without the teeth of the net.
    fn fine(&self, k: usize) -> Surf {
        let w = self.nx + 1;
        let rows = self.p.len() / w;
        let share = |t: f64| {
            let u = 1.0 - t;
            [
                u * u * u,
                3.0 * t * t * t - 6.0 * t * t + 4.0,
                3.0 * u * u * u - 6.0 * u * u + 4.0,
                t * t * t,
            ]
            .map(|x| x / 6.0)
        };
        // Beyond the rim the sheet goes on straight.
        let along = |get: &dyn Fn(usize) -> V, n: usize, i: usize| {
            let (c, t) = (i / k, (i % k) as f64 / k as f64);
            let (c, t) = if c + 1 == n { (c - 1, 1.0) } else { (c, t) };
            let at = |j: i64| {
                if j < 0 {
                    get(0) * 2.0 - get(1)
                } else if j >= n as i64 {
                    get(n - 1) * 2.0 - get(n - 2)
                } else {
                    get(j as usize)
                }
            };
            let q = share(t);
            (0..4).fold(v(0.0, 0.0, 0.0), |s, m| {
                s + at(c as i64 + m as i64 - 1) * q[m]
            })
        };
        let (nx, nz) = ((w - 1) * k, (rows - 1) * k);
        let mut mid = Vec::with_capacity(rows * (nx + 1));
        for j in 0..rows {
            mid.extend((0..=nx).map(|i| along(&|c| self.p[j * w + c], w, i)));
        }
        let mut s = Surf::default();
        for j in 0..=nz {
            s.v.extend((0..=nx).map(|i| along(&|c| mid[c * (nx + 1) + i], rows, j)));
        }
        let row = nx as u32 + 1;
        for j in 0..nz as u32 {
            for i in 0..nx as u32 {
                let a = j * row + i;
                s.push(a, a + row, a + 1);
                s.push(a + 1, a + row, a + row + 1);
            }
        }
        s
    }
}

/// Sheet pressed into a ball of the radius `ball` (m) and let go; `gives` is the angle (rad) at which a fold
/// stays.
pub(super) fn crush(a: f64, b: f64, ball: f64, gives: f64, seed: u64) -> Sheet {
    let mut s = Sheet::new(a, b, 84, seed);
    let from = 0.5 * a.hypot(b) * 1.02;
    let steps = 300;
    for i in 0..steps {
        let q = (i as f64 / (steps as f64 * 0.93)).min(1.0);
        let r = from + (ball - from) * (1.0 - (1.0 - q).powf(1.35));
        // Hands do not press evenly.
        let limit = |p: V| {
            let l = p.norm();
            let d = p * (1.0 / l.max(1e-9));
            let r = r * (1.0 + 0.16 * noise(seed + 9, d * 1.1, 2) * q);
            if l > r { d * r } else { p }
        };
        s.advance(0.80, 0.0, gives, 6, limit);
    }
    // It springs open and settles on the table.
    for _ in 0..70 {
        s.advance(0.86, 0.0, gives, 6, |p| p);
    }
    let low = s.p.iter().fold(f64::INFINITY, |m, p| m.min(p.y));
    s.p.iter_mut().chain(&mut s.old).for_each(|p| p.y -= low);
    for _ in 0..40 {
        s.advance(0.9, 1.2e-5, gives, 6, |p| v(p.x, p.y.max(0.0), p.z));
    }
    s
}

pub(super) fn crumpled_paper(cx: &Cx) -> Result<Parts, String> {
    // Copy paper: 0.1 mm, 3 GPa, yields at 30 MPa (usual orders, unverified). A crease is a few
    // thicknesses wide.
    let t = 1.0e-4;
    let back = elastic_springback_curvature(
        Pressure::new(30.0e6 * cx.si("continuum.crease.yield.scale")?),
        Pressure::new(3.0e9 * cx.si("continuum.crease.modulus.scale")?),
        Length::new(t),
    )
    .value();
    let gives = back * 4.0 * t;
    let (a, b) = (1e-2 * cx.get("length"), 1e-2 * cx.get("width"));
    // Layers cannot be closer than the points of the net allow.
    let least = (0.75 * a * b * (a / 84.0) / (4.0 / 3.0 * PI)).cbrt();
    let ball = (0.5e-2 * cx.get("ball")).max(least);
    let s = crush(a, b, ball, gives, cx.count("seed") as u64);
    let mut all = s.fine(4);
    let mid = s.p.iter().fold(v(0.0, 0.0, 0.0), |m, p| m + *p) * (1.0 / s.p.len() as f64);
    all.map(|p| v(p.x - mid.x, p.y + 1e-4, p.z - mid.z));
    Ok(vec![all.round(paper([0.86, 0.86, 0.84], 4.0e-6, 5.0e-4, 0.16, 741)?)?].into())
}

/// Length (m) over which two layers have parted when their ends stand `open` apart: there the energy that
/// one more piece would set free, `3 E h³ δ² / (16 a⁴)`, is just the toughness of the glue.
pub(super) fn parted(open: f64, h: f64, e: f64, tough: f64) -> f64 {
    (3.0 * e * h.powi(3) * open * open / (16.0 * tough)).powf(0.25)
}

/// Share of the opening at the distance `x` from the end of a layer that is held at `a`: a beam with a load
/// at its end.
fn beam(x: f64, a: f64) -> f64 {
    let q = (x / a.max(1e-9)).min(1.0);
    1.0 - 1.5 * q + 0.5 * q.powi(3)
}

pub(super) fn delaminated(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let rng = Rng::new(seed, 0xDE1A);
    let h = 1e-3 * cx.get("ply");
    let open = 1e-3 * cx.get("opening");
    let tough =
        cx.get("toughness") * cx.si("continuum.fracture_modes.delamination_toughness_scale")?;
    // Birch along and across the grain, wet (orders of magnitude, unverified).
    let modulus = |i: usize| if i % 2 == 0 { 8.0e9 } else { 0.5e9 };
    let plies = 7;
    // Share of the opening in each joint, from the bottom up.
    let shares = [0.0, 0.04, 0.0, 0.16, 0.26, 0.54];
    let (end, wide) = (0.11, 0.075);
    let long = 0.24;
    let mut along = Surf::default();
    let mut cross = Surf::default();
    let splinter = |i: usize, z: f64| {
        let q = v(z / 0.006, i as f64 * 9.0, 0.0);
        let rough = if i % 2 == 0 { 5.0e-3 } else { 1.6e-3 };
        rough * noise(seed + i as u64, q, 6).max(-0.6)
    };
    let mut slivers = Surf::default();
    let lift = |i: usize, x: f64, z: f64| {
        (1..=i)
            .map(|k| {
                let o = open * shares[k - 1];
                if o <= 0.0 {
                    return 0.0;
                }
                let a = parted(o, h, modulus(k), tough).min(0.9 * long);
                // It opens more at one corner.
                let corner = 1.0
                    + 0.45 * z / wide
                    + 0.12 * noise(seed + 30, v(z / 0.05, k as f64 * 3.0, 0.0), 2);
                o * corner * beam(end - x, a)
            })
            .sum::<f64>()
    };
    for i in 0..plies {
        let y0 = i as f64 * h;
        let (nx, nz) = (150, 90);
        let body = |top: bool| {
            let mut s = Surf::grid(nx, nz, false, |u, w| {
                let z = wide * (1.0 - 2.0 * w);
                let to = end + splinter(i, z);
                let x = end - long + (to - (end - long)) * u.powf(0.7);
                let wave = 2.0e-4
                    * noise(seed + 50 + i as u64, v(x, 0.0, z) * 40.0, 2)
                    * f64::from(u8::from(i + 1 == plies));
                let y = y0 + lift(i, x, z) + wave + if top { h - 4e-5 } else { 4e-5 };
                v(x, y, z)
            });
            if !top {
                s.t.iter_mut().for_each(|t| t.swap(1, 2));
            }
            s
        };
        let (a, b) = (body(true), body(false));
        let cols = nx + 1;
        let mut s = a;
        let n = s.v.len() as u32;
        s.v.extend(b.v);
        s.t.extend(b.t.iter().map(|t| t.map(|i| i + n)));
        // Edges all around.
        let mut rim = |p: u32, q: u32| {
            s.push(p, q, n + q);
            s.push(p, n + q, n + p);
        };
        let at = |i: usize, j: usize| (j * cols + i) as u32;
        for j in 0..nz {
            rim(at(nx, j + 1), at(nx, j));
            rim(at(0, j), at(0, j + 1));
        }
        for i in 0..nx {
            rim(at(i + 1, 0), at(i, 0));
            rim(at(i, nz), at(i + 1, nz));
        }
        if i % 2 == 0 {
            along.add(s);
        } else {
            cross.add(s);
        }
        // Splinters that still hang between the layers.
        for k in 0..26u32 {
            let u = |c| rng.uniform_f64(k, i as u32 + 1, c);
            if i == 0 || shares[i - 1] <= 0.0 {
                break;
            }
            let z = wide * (2.0 * u(0) - 1.0) * 0.95;
            let a = parted(open * shares[i - 1], h, modulus(i), tough);
            let x = end - a * (0.25 + 0.7 * u(1));
            let l = 0.004 + 0.02 * u(2) * u(3);
            let y = y0 + lift(i, x, z);
            let path: Vec<V> = (0..=6)
                .map(|q| {
                    let q = f64::from(q) / 6.0;
                    v(
                        x + l * q,
                        y + lift(i, x + l * q, z) - lift(i, x, z) - 0.32 * l * q * q,
                        z + 0.12 * l * q * (u(4) - 0.5),
                    )
                })
                .collect();
            let r = 1.0e-4 + 2.2e-4 * u(5);
            slivers.add(Surf::tube(&path, 5, |q| r * (1.0 - 0.13 * q as f64)));
        }
    }
    let birch = |seed| stuff::wood([0.55, 0.40, 0.25], [0.38, 0.24, 0.13], 0.0, seed);
    let mut parts = vec![along.with(birch(751)?)?, slivers.round(birch(757)?)?];
    // The grain of every second layer runs across: the same wood, turned.
    let quarter = Mat3::from_rows([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]]);
    let back = quarter.transpose();
    cross.map(|p| back.mul_vec(p));
    let turned = Parts::from(vec![cross.with(birch(761)?)?]).placed(&Placement {
        rotation: quarter,
        ..Placement::default()
    })?;
    parts.extend(turned.primitives);
    // The open end points to the left.
    let half = Mat3::from_rows([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]]);
    Parts::from(parts).placed(&Placement {
        rotation: half,
        ..Placement::default()
    })
}
