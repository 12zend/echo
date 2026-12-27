//! Order that grows by itself: a snow crystal, two liquids that part, a raft of bubbles with faults.

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{Length, Quantity, Time};
use echo_light::geometry::HerdCopy;
use echo_light::integrator::Primitive;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::Grain;
use echo_thermo::phase_field::cahn_hilliard::{CahnHilliard, CahnHilliardParams};
use rayon::prelude::*;

use super::kit::{
    BACKDROP, canvas, clear, copy, dice, joined, normal, paint, pictured, smooth, stage, still,
    text,
};
use crate::gallery::{Light, View};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, noise, v};
use crate::surfaces::{bare, soapy};
use crate::{Cx, Group, Parts, Phenomenon, input, rgb, stuff};

/// Numbers of the growth rule: vapour far away, attachment of tips, of hollows with little vapour, the
/// vapour below which that happens, share that freezes at once, melting of the layer and of the ice.
#[derive(Debug, Clone, Copy)]
pub(super) struct Rule {
    pub(super) vapour: f64,
    pub(super) beta: f64,
    pub(super) alpha: f64,
    pub(super) theta: f64,
    pub(super) kappa: f64,
    pub(super) mu: f64,
    pub(super) gamma: f64,
}

/// Snow crystal on a lattice of hexagons (Gravner & Griffeath 2008, Physica D 237, 385): vapour spreads, a
/// part of it freezes in a layer at the edge, and the layer becomes ice where enough of it or enough
/// neighbours of ice are together.
pub(super) struct Flake {
    pub(super) radius: i32,
    pub(super) wide: usize,
    ice: Vec<bool>,
    layer: Vec<f64>,
    /// Mass of ice in each cell.
    pub(super) mass: Vec<f64>,
    air: Vec<f64>,
    inside: Vec<bool>,
}

const AROUND: [(i32, i32); 6] = [(1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1)];

impl Flake {
    pub(super) fn new(radius: i32, vapour: f64) -> Self {
        let wide = (2 * radius + 1) as usize;
        let n = wide * wide;
        let mut f = Self {
            radius,
            wide,
            ice: vec![false; n],
            layer: vec![0.0; n],
            mass: vec![0.0; n],
            air: vec![vapour; n],
            inside: vec![false; n],
        };
        for k in 0..n {
            let (i, j) = f.cell(k);
            f.inside[k] = i.abs().max(j.abs()).max((i + j).abs()) < radius;
        }
        let c = f.at(0, 0);
        f.ice[c] = true;
        f.mass[c] = 1.0;
        f.air[c] = 0.0;
        f
    }

    fn at(&self, i: i32, j: i32) -> usize {
        (j + self.radius) as usize * self.wide + (i + self.radius) as usize
    }

    fn cell(&self, k: usize) -> (i32, i32) {
        (
            (k % self.wide) as i32 - self.radius,
            (k / self.wide) as i32 - self.radius,
        )
    }

    /// Water of all kinds inside the rim.
    #[cfg(test)]
    pub(super) fn total(&self) -> f64 {
        (0..self.ice.len())
            .filter(|&k| self.inside[k])
            .map(|k| self.air[k] + self.layer[k] + self.mass[k])
            .sum()
    }

    pub(super) fn step(&mut self, r: &Rule) {
        let w = self.wide as i64;
        let around: [i64; 6] = AROUND.map(|(i, j)| i64::from(j) * w + i64::from(i));
        let next = |k: usize, d: i64| (k as i64 + d) as usize;
        let (ice, air, inside) = (&self.ice, &self.air, &self.inside);
        // Vapour does not enter the ice.
        let spread: Vec<f64> = (0..ice.len())
            .into_par_iter()
            .with_min_len(4096)
            .map(|k| {
                if !inside[k] {
                    return r.vapour;
                }
                if ice[k] {
                    return 0.0;
                }
                let sum: f64 = around
                    .iter()
                    .map(|&d| {
                        let q = next(k, d);
                        if ice[q] { air[k] } else { air[q] }
                    })
                    .sum();
                (sum + air[k]) / 7.0
            })
            .collect();
        self.air = spread;
        let edge: Vec<(usize, u32)> = (0..self.ice.len())
            .into_par_iter()
            .with_min_len(4096)
            .filter_map(|k| {
                if self.ice[k] || !self.inside[k] {
                    return None;
                }
                let n = around.iter().filter(|&&d| self.ice[next(k, d)]).count() as u32;
                (n > 0).then_some((k, n))
            })
            .collect();
        for &(k, _) in &edge {
            let d = self.air[k];
            self.layer[k] += (1.0 - r.kappa) * d;
            self.mass[k] += r.kappa * d;
            self.air[k] = 0.0;
        }
        let joins: Vec<usize> = edge
            .iter()
            .filter(|&&(k, n)| {
                let b = self.layer[k];
                match n {
                    1 | 2 => b >= r.beta,
                    3 => {
                        b >= 1.0 || {
                            let near: f64 = around.iter().map(|&d| self.air[next(k, d)]).sum();
                            near + self.air[k] < r.theta && b >= r.alpha
                        }
                    }
                    _ => true,
                }
            })
            .map(|e| e.0)
            .collect();
        for k in joins {
            self.ice[k] = true;
            self.mass[k] += self.layer[k];
            self.layer[k] = 0.0;
        }
        for &(k, _) in &edge {
            if !self.ice[k] {
                self.air[k] += r.mu * self.layer[k] + r.gamma * self.mass[k];
                self.layer[k] *= 1.0 - r.mu;
                self.mass[k] *= 1.0 - r.gamma;
            }
        }
    }

    /// How far the longest arm reaches, in cells.
    pub(super) fn reach(&self) -> i32 {
        (0..self.radius)
            .rev()
            .find(|&i| self.ice[self.at(i, 0)])
            .unwrap_or(0)
    }

    /// Closed body of ice with the cells `h` wide whose half thickness is `deep` times the mass.
    fn body(
        &self,
        h: f64,
        deep: impl Fn(f64) -> f64,
    ) -> Result<echo_light::geometry::Mesh, String> {
        // The mass jumps from cell to cell; the faces of ice are smooth.
        let mut t: Vec<f64> = (0..self.ice.len())
            .map(|k| if self.ice[k] { deep(self.mass[k]) } else { 0.0 })
            .collect();
        let w = self.wide as i64;
        for _ in 0..4 {
            let old = t.clone();
            for k in 0..t.len() {
                if !self.ice[k] {
                    continue;
                }
                let (mut sum, mut all) = (2.0 * old[k], 2.0);
                for (i, j) in AROUND {
                    let q = (k as i64 + i64::from(j) * w + i64::from(i)) as usize;
                    // The edge is thin.
                    sum += if self.ice[q] { old[q] } else { 0.25 * old[k] };
                    all += 1.0;
                }
                t[k] = sum / all;
            }
        }
        let mut names = vec![u32::MAX; self.ice.len()];
        let (mut up, mut down) = (Surf::default(), Surf::default());
        for k in 0..self.ice.len() {
            if self.ice[k] {
                let (i, j) = self.cell(k);
                names[k] = up.v.len() as u32;
                let (x, z) = (
                    h * (f64::from(i) + 0.5 * f64::from(j)),
                    -h * 0.75f64.sqrt() * f64::from(j),
                );
                up.v.push(v(x, t[k], z));
                down.v.push(v(x, -0.6 * t[k], z));
            }
        }
        let mut edges = std::collections::BTreeMap::new();
        for k in 0..self.ice.len() - self.wide - 1 {
            let (a, b, c, d) = (
                names[k],
                names[k + 1],
                names[k + self.wide],
                names[k + self.wide + 1],
            );
            for f in [[a, b, c], [b, d, c]] {
                if f.contains(&u32::MAX) {
                    continue;
                }
                up.t.push(f);
                down.t.push([f[0], f[2], f[1]]);
                for (p, q) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
                    if edges.remove(&(q, p)).is_none() {
                        edges.insert((p, q), ());
                    }
                }
            }
        }
        let mut wall = Surf::default();
        for (p, q) in edges.into_keys() {
            let n = wall.v.len() as u32;
            wall.v.extend([
                up.v[p as usize],
                up.v[q as usize],
                down.v[q as usize],
                down.v[p as usize],
            ]);
            wall.t.push([n, n + 2, n + 1]);
            wall.t.push([n, n + 3, n + 2]);
        }
        joined(vec![up, down, wall])
    }
}

/// Crystal whose arms reach `reach` cells.
pub(super) fn grown(rule: &Rule, radius: i32, reach: i32) -> (Flake, usize) {
    let mut f = Flake::new(radius, rule.vapour);
    let mut steps = 0;
    while f.reach() < reach && steps < 60_000 {
        f.step(rule);
        steps += 1;
    }
    (f, steps)
}

/// Loose wool: fibres that wander in a layer below `y = 0`, over a square of the side `2 half`.
fn wool(half: f64, count: usize, thick: f64, seed: u64) -> Surf {
    let rng = Rng::new(seed, 0x3001);
    let parts: Vec<Surf> = (0..count)
        .into_par_iter()
        .map(|i| {
            let u = dice(&rng, i, 0);
            let mut p = v(
                2.4 * half * (u(0) - 0.5),
                -thick * (6.0 + 26.0 * u(1)),
                2.4 * half * (u(2) - 0.5),
            );
            let mut a = 2.0 * PI * u(3);
            let turn = 2.2 * (u(4) - 0.5) / half;
            let ds = half / 26.0;
            let start = p.y;
            let path: Vec<_> = (0..46)
                .map(|k| {
                    let q = p;
                    let w = noise(seed + 7 * i as u64, v(f64::from(k) * 0.21, 0.0, 0.0), 2);
                    a += ds * turn + 0.22 * w;
                    p = p + v(a.cos(), 0.0, a.sin()) * ds;
                    p.y = start
                        + thick
                            * 8.0
                            * noise(seed + 9 * i as u64, v(f64::from(k) * 0.16, 3.0, 0.0), 2);
                    q
                })
                .collect();
            Surf::tube(&path, 7, |_| thick * (0.75 + 0.5 * u(5)))
        })
        .collect();
    let mut all = Surf::default();
    parts.into_iter().for_each(|s| all.add(s));
    all
}

fn snowflake(cx: &Cx) -> Result<Parts, String> {
    let rule = Rule {
        vapour: cx.get("vapour"),
        beta: cx.get("anisotropy"),
        alpha: 0.08,
        theta: 0.025,
        kappa: cx.get("freezing"),
        mu: 0.07,
        gamma: 0.00005,
    };
    let radius = 135;
    let full = 0.82 * f64::from(radius);
    // The tips of a dendrite grow steadily.
    let reach = (full * cx.time / (60.0 * cx.get("minutes"))).clamp(2.0, full);
    let (flake, _) = grown(&rule, radius, reach as i32);
    let half = 0.5e-3 * cx.get("size");
    let h = half / full;
    let mesh = flake.body(h, |m| {
        0.0045 * half * (0.4 + 1.6 * (m - 0.6).clamp(0.0, 2.0))
    })?;
    let mut parts: Vec<Primitive> = Vec::new();
    // It leans on the fibres.
    let lean = upright(v(0.10, 1.0, 0.07), 0.2);
    let ice = clear(still("ice")?, None, None);
    parts.push(herd(
        vec![std::sync::Arc::new(mesh)],
        vec![HerdCopy {
            mesh: 0,
            rotation: lean,
            scale: 1.0,
            position: v(0.0, 0.055 * half, 0.0),
        }],
        ice.clone(),
    ));
    // Broken pieces of others and rimed grains between the fibres.
    let rng = Rng::new(5, 0x5F0);
    let small = grown(&rule, 60, 40).0.body(h, |_| 0.004 * half)?;
    let bits: Vec<HerdCopy> = (0..26)
        .map(|i| {
            let u = dice(&rng, i, 0);
            let r = half * (1.05 + 1.3 * u(0));
            let a = 2.0 * PI * u(1);
            HerdCopy {
                mesh: 0,
                rotation: upright(v(1.4 * (u(2) - 0.5), 0.8, 1.4 * (u(3) - 0.5)), 6.0 * u(4)),
                scale: 0.25 + 0.6 * u(5) * u(5),
                position: v(r * a.cos(), -0.02 * half * u(6), r * a.sin()),
            }
        })
        .collect();
    parts.push(herd(vec![std::sync::Arc::new(small)], bits, ice));
    let fibre = |c: [f64; 3], seed: u32| {
        stuff::Kit {
            tones: vec![rgb::reflectance(c.map(|x| 0.5 * x)), rgb::reflectance(c)],
            tone: stuff::grain(
                0.5,
                (0.0, 1.0),
                vec![stuff::fractal([2e-4; 3], 3, 0.5, seed)],
            ),
            index: 1.5,
            alpha: Grain::even(0.35),
            relief: None,
            through: 0.25,
            lying: false,
        }
        .made()
    };
    parts.push(wool(1.6 * half, 900, 1.3e-5, 1).round(fibre([0.035, 0.055, 0.12], 81)?)?);
    parts.push(wool(1.6 * half, 420, 1.1e-5, 5000).round(fibre([0.1, 0.03, 0.045], 82)?)?);
    let far = 6.0 * half;
    parts.push(
        Surf::heights((far, far), (2, 2), |_, _| -5.5e-4)
            .with(stuff::fleece([0.02, 0.025, 0.045], 83)?)?,
    );
    Parts::from(parts).placed(&crate::Placement {
        position: v(0.0, 1.0, 0.0),
        // Everything a hundred times as large: rays need room between the faces of the thin ice.
        scale: 100.0,
        ..crate::Placement::default()
    })
}

/// Composition of two liquids that part, on `n × n` cells after the time `t` of the model.
pub(super) fn parted(n: usize, mean: f64, t: f64, seed: u64) -> Result<Vec<f64>, String> {
    let rng = Rng::new(seed, 0xCA41);
    let start = (0..n * n)
        .map(|i| {
            let u = |k| rng.uniform_f64(i as u32, 0, k);
            mean + 0.05 * normal(u(0), u(1))
        })
        .collect();
    let one = Quantity::new;
    let mut s = CahnHilliard::new(
        n,
        n,
        CahnHilliardParams {
            dx: Length::new(1.0),
            mobility: one(1.0),
            kappa: one(0.5),
            barrier_height: one(1.0),
        },
        start,
    )
    .map_err(text)?;
    let dt = 0.04;
    for _ in 0..(t / dt) as usize {
        s.step_explicit(Time::new(dt)).map_err(text)?;
    }
    Ok(s.composition().to_vec())
}

/// Smooth value between the cells of a table that repeats.
fn between(f: &[f64], n: usize, x: f64, y: f64) -> f64 {
    let (i, j) = (x.floor(), y.floor());
    let (a, b) = (x - i, y - j);
    let w = |t: f64| {
        let (p, q) = (t * t, t * t * t);
        [
            (1.0 - 3.0 * t + 3.0 * p - q) / 6.0,
            (4.0 - 6.0 * p + 3.0 * q) / 6.0,
            (1.0 + 3.0 * t + 3.0 * p - 3.0 * q) / 6.0,
            q / 6.0,
        ]
    };
    let (wa, wb) = (w(a), w(b));
    let mut s = 0.0;
    for (l, p) in wb.iter().enumerate() {
        for (k, q) in wa.iter().enumerate() {
            let c = |x: f64, d: usize| (x as i64 + d as i64 - 1).rem_euclid(n as i64) as usize;
            s += p * q * f[c(j, l) * n + c(i, k)];
        }
    }
    s
}

fn phase_separation(cx: &Cx) -> Result<Parts, String> {
    let n = 160;
    // One unit of the model is 0.4 s: domains of a millimetre after some minutes.
    let f = parted(n, cx.get("mean"), cx.time / 0.4, cx.count("seed") as u64)?;
    let r = 0.042;
    let (floor, deep) = (0.0022, 0.0030);
    let share = |x: f64, z: f64| {
        let q = |t: f64| (t / r + 1.0) * 0.5 * n as f64;
        0.5 + 0.5 * between(&f, n, q(x), q(z))
    };
    // The dye goes with one of the liquids; light crosses the layer twice above white paper.
    let light = [0.86, 0.76, 0.42];
    let dark = [0.03, 0.12, 0.30];
    let liquid = Surf::grid(256, 60, true, |a, b| {
        let (s, c) = (2.0 * PI * a).sin_cos();
        let q = (r - 1e-5) * (1.0 - b);
        // The liquid climbs at the wall.
        v(q * c, deep + 0.0011 * (-(r - q) / 0.0022).exp(), -q * s)
    });
    let top = canvas(0.02, 1.35, 0.02, 1e-6, 91);
    let top = stuff::Kit {
        alpha: Grain::even(0.02),
        ..top
    }
    .made()?;
    let pattern = pictured(
        liquid,
        [900, 900],
        |a, b| {
            let (x, z) = (r * (2.0 * a - 1.0), r * (2.0 * b - 1.0));
            let s = smooth(0.12, 0.88, share(x, z));
            // Beer's law between the two colours.
            let c: [f64; 3] = std::array::from_fn(|k| {
                (f64::ln(light[k]) * (1.0 - s) + f64::ln(dark[k]) * s).exp()
            });
            // The drop's rim bends the light: a thin bright and dark line.
            let e = 2e-4;
            let slope = (share(x + e, z + e) - share(x - e, z - e)) / (2.0 * e) * 6e-5;
            c.map(|c| (c * (1.0 + slope.clamp(-0.35, 0.35))).clamp(0.0, 1.0))
        },
        |p| [0.5 + 0.5 * p.x / r, 0.5 + 0.5 * p.z / r],
        top,
    )?;
    let wall = 0.0014;
    let dish = Surf::lathe(
        &[
            (0.0, 0.0006),
            (r - 0.003, 0.0006),
            (r - 0.002, 0.0),
            (r + wall - 0.0004, 0.0),
            (r + wall, 0.0004),
            (r + wall, 0.0155),
            (r + 0.5 * wall, 0.016),
            (r, 0.0155),
            (r, floor),
            (0.0, floor),
        ],
        160,
    );
    let paper = Surf::block(v(-0.075, 1e-4, -0.06), v(0.085, 3e-4, 0.066), 5e-5);
    let mut lid = Surf::lathe(
        &[
            (0.0, 0.0),
            (r + 0.0035, 0.0),
            (r + 0.0045, 0.001),
            (r + 0.0045, 0.009),
            (r + 0.0032, 0.009),
            (r + 0.0032, 0.0013),
            (0.0, 0.0013),
        ],
        160,
    );
    lid.map(|p| p + v(-0.125, 0.0003, -0.045));
    let mut dish = dish;
    dish.map(|p| p + v(0.0, 0.0004, 0.0));
    let glass = clear(still("N-BK7")?, None, None);
    let mut rest = paper;
    rest.map(|p| v(p.x * 0.99 + 0.05 * p.z, p.y, p.z - 0.05 * p.x));
    let parts = vec![
        pattern,
        dish.round(glass.clone())?,
        lid.round(glass)?,
        rest.with(stuff::leaf_of_paper([0.86, 0.855, 0.83], 92)?)?,
    ];
    stage(cx, parts.into(), stuff::walnut(0.5, 93)?)
}

/// Bubbles of the diameter 1 that pull each other together and push away what comes too near: places after
/// they have come to rest, from a patchwork of `grains` lattices with gaps, in a disc of the radius `r`.
pub(super) fn raft(r: f64, grains: usize, holes: f64, seed: u64) -> Vec<[f64; 2]> {
    let rng = Rng::new(seed, 0xB4A6);
    let seeds: Vec<[f64; 3]> = (0..grains.max(1))
        .map(|i| {
            let u = dice(&rng, i, 0);
            let (q, a) = (
                r * (0.25 + 0.75 * u(0)),
                2.0 * PI * (i as f64 + 0.4 * u(1)) / grains as f64,
            );
            let at = if i == 0 && grains < 3 { 0.6 * r } else { q };
            [at * a.cos(), at * a.sin(), PI / 3.0 * u(2)]
        })
        .collect();
    let mut p: Vec<[f64; 2]> = Vec::new();
    let m = (1.3 * r) as i32 + 2;
    for (k, s) in seeds.iter().enumerate() {
        let (sn, cs) = s[2].sin_cos();
        for j in -2 * m..2 * m {
            for i in -2 * m..2 * m {
                let (x, y) = (
                    f64::from(i) + 0.5 * f64::from(j & 1),
                    f64::from(j) * 0.75f64.sqrt(),
                );
                let q = [x * cs - y * sn, x * sn + y * cs];
                let near = |s: &[f64; 3]| (q[0] - s[0]).hypot(q[1] - s[1]);
                let own = seeds.iter().map(near).fold(f64::INFINITY, f64::min) >= near(s) - 1e-9;
                let id = ((i + 500) as u32) << 10 | (j + 500) as u32;
                if own
                    && q[0].hypot(q[1]) < r
                    && rng.uniform_f64(id, 1, k as u32) >= holes
                    && p.iter().all(|a| (a[0] - q[0]).hypot(a[1] - q[1]) > 0.72)
                {
                    p.push(q);
                }
            }
        }
    }
    let cell = 1.6;
    let side = (2.0 * (r + 3.0) / cell) as usize + 1;
    let mut speed = vec![[0.0; 2]; p.len()];
    for _ in 0..700 {
        let mut boxes = vec![Vec::new(); side * side];
        let slot = |q: &[f64; 2]| {
            let c = |x: f64| (((x + r + 3.0) / cell).max(0.0) as usize).min(side - 1);
            (c(q[0]), c(q[1]))
        };
        for (i, q) in p.iter().enumerate() {
            let (a, b) = slot(q);
            boxes[b * side + a].push(i);
        }
        let force: Vec<[f64; 2]> = p
            .par_iter()
            .enumerate()
            .map(|(i, q)| {
                let (a, b) = slot(q);
                let mut f = [-0.0004 * q[0], -0.0004 * q[1]];
                for y in b.saturating_sub(1)..=(b + 1).min(side - 1) {
                    for x in a.saturating_sub(1)..=(a + 1).min(side - 1) {
                        for &k in &boxes[y * side + x] {
                            if k == i {
                                continue;
                            }
                            let d = [q[0] - p[k][0], q[1] - p[k][1]];
                            let l = d[0].hypot(d[1]);
                            if l < 1.55 {
                                // Stiff when squeezed, a weak pull of the bent water surface beyond.
                                let s = if l < 1.0 {
                                    1.0 - l
                                } else {
                                    -0.12 * (l - 1.0) * (1.55 - l)
                                };
                                f[0] += s * d[0] / l;
                                f[1] += s * d[1] / l;
                            }
                        }
                    }
                }
                f
            })
            .collect();
        for i in 0..p.len() {
            for k in 0..2 {
                speed[i][k] = 0.9 * speed[i][k] + 0.25 * force[i][k];
                p[i][k] += speed[i][k];
            }
        }
    }
    p
}

/// Number of neighbours of each bubble that is away from the rim.
#[cfg(test)]
pub(super) fn neighbours(p: &[[f64; 2]], r: f64) -> Vec<usize> {
    p.iter()
        .filter(|q| q[0].hypot(q[1]) < r)
        .map(|q| {
            p.iter()
                .filter(|a| {
                    let l = (a[0] - q[0]).hypot(a[1] - q[1]);
                    l > 0.0 && l < 1.3
                })
                .count()
        })
        .collect()
}

fn bubble_raft(cx: &Cx) -> Result<Parts, String> {
    let d = cx.get("bubble") * 1e-3;
    let r = 0.047;
    let p = raft(
        0.93 * r / d,
        cx.count("grains"),
        cx.get("holes") * 1e-2,
        cx.count("seed") as u64,
    );
    let level = 0.012;
    // A bubble much smaller than the capillary length floats with most of it below; the cap above is a film
    // of the same curvature as the ball.
    let a = 0.5 * d;
    let dome = {
        let profile: Vec<(f64, f64)> = (0..=18)
            .map(|i| {
                let t = 0.5 * PI * f64::from(i) / 18.0;
                (if i == 18 { 0.0 } else { a * t.cos() }, 0.92 * a * t.sin())
            })
            .collect();
        shared(Surf::lathe(&profile, 36), true)?
    };
    // Water rises to the rim of each cap.
    let ring = {
        let profile: Vec<(f64, f64)> = (0..=8)
            .map(|i| {
                let t = f64::from(i) / 8.0;
                (a * (1.16 - 0.17 * t), 0.24 * a * t * t)
            })
            .collect();
        shared(Surf::lathe(&profile, 36), true)?
    };
    let rng = Rng::new(9, 0xF01);
    let copies: Vec<HerdCopy> = p
        .iter()
        .enumerate()
        .map(|(i, q)| {
            copy(
                0,
                v(q[0] * d, level, q[1] * d),
                0.985 + 0.02 * rng.uniform_f64(i as u32, 0, 0),
            )
        })
        .collect();
    // Below them the ball of air: seen from above, its lower face throws the light back.
    let bowl = {
        let profile: Vec<(f64, f64)> = (0..=18)
            .map(|i| {
                let t = 0.5 * PI * f64::from(i) / 18.0;
                (
                    if i == 0 { 0.0 } else { 0.985 * a * t.sin() },
                    -0.985 * a * t.cos(),
                )
            })
            .collect();
        shared(Surf::lathe(&profile, 36), true)?
    };
    let film = bare(vec![soapy(ScalarField::Uniform(cx.get("film") * 1e-9))?]);
    let water = paint([0.012, 0.014, 0.018], 0.0)?;
    let mut dish = Surf::lathe(
        &[
            (0.0, 0.0),
            (r + 0.003, 0.0),
            (r + 0.006, 0.002),
            (r + 0.009, 0.021),
            (r + 0.0075, 0.022),
            (r + 0.006, 0.021),
            (r + 0.003, 0.004),
            (0.0, 0.003),
        ],
        160,
    );
    dish.map(|p| p + v(0.0, 1e-4, 0.0));
    let sheet = Surf::grid(160, 40, true, |u, w| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let q = (r + 0.0045) * (1.0 - w);
        v(
            q * c,
            level + 0.0016 * (-(r + 0.0045 - q) / 0.002).exp() - 2e-5,
            -q * s,
        )
    });
    let parts = vec![
        herd(vec![dome], copies.clone(), film),
        herd(vec![ring], copies.clone(), water.clone()),
        herd(vec![bowl], copies, paint([0.03, 0.034, 0.042], 0.0)?),
        sheet.round(water)?,
        dish.round(stuff::glaze([0.02, 0.021, 0.024], 0.12, 95)?)?,
    ];
    stage(cx, parts.into(), stuff::oak(0.5, 96)?)
}

pub(super) const SNOWFLAKE: Phenomenon = Phenomenon {
    id: "snowflake",
    label: "手袋に落ちた雪の結晶",
    group: Group::Pattern,
    terms: &["PH-19-004", "PH-09-016", "PH-19-016"],
    about: "水蒸気が六角の格子の上を広がり、縁に凍りつく規則だけから、枝が枝を出す六方対称の結晶が育つ（Gravner と Griffeath 2008 の模型）。突き出た所ほど蒸気がよく届くので枝になり、枝の横にまた枝が出る。氷の厚さは各格子に凍った量から決める。規則の数値は同論文の樹枝状の例に近い値（unverified）で、気温や湿度との対応は解かない。背景の毛糸の繊維は乱数。全体を 100 倍に拡大して置く",
    inputs: &[
        input("size", "結晶の直径", "mm", 3.0, 0.5, 8.0),
        input("vapour", "遠くの水蒸気 ρ", "1", 0.5, 0.3, 0.9),
        input("anisotropy", "先端の凍りにくさ β", "1", 1.4, 1.05, 3.0),
        input("freezing", "すぐ凍る割合 κ", "1", 0.003, 0.0, 0.2),
        input("minutes", "育つ時間", "分", 20.0, 5.0, 60.0),
    ],
    duration: Some(2400.0),
    view: View::new([0.06, 1.72, 0.40], [0.0, 1.0, 0.0], 25.0, Light::Overcast),
    build: snowflake,
};

pub(super) const PHASE_SEPARATION: Phenomenon = Phenomenon {
    id: "phase_separation",
    label: "混ざった二つの液が分かれる",
    group: Group::Pattern,
    terms: &["PH-19-012", "PH-06-051", "PH-06-052"],
    about: "一様に混ぜた二つの液（色素が片方だけに溶ける）が、薄い層の中で分かれていく。はじめは至る所で濃さのむらが育ち（スピノーダル分解）、決まった幅の模様になる。後は小さい所がやせて大きい所が太る（オストワルド熟成）。カーン・ヒリアード方程式の計算。液の流れと重さは入れない。長さと時間の目盛りは、高分子の水溶液どうしを想定した仮の値（unverified）。はじめのゆらぎは乱数",
    inputs: &[
        input(
            "mean",
            "平均の濃さ（−1 から 1、0 が半々）",
            "1",
            -0.22,
            -0.55,
            0.55,
        ),
        input("seed", "初めのゆらぎの種", "1", 1.0, 0.0, 999.0),
        BACKDROP,
    ],
    duration: Some(200.0),
    view: View::new([0.03, 0.17, 0.15], [-0.01, 0.0, 0.0], 32.0, Light::Void),
    build: phase_separation,
};

pub(super) const BUBBLE_RAFT: Phenomenon = Phenomenon {
    id: "bubble_raft",
    label: "シャボン玉のいかだと結晶の欠陥",
    group: Group::Pattern,
    terms: &["PH-19-034"],
    about: "石けん水に浮かべた同じ大きさの小さな泡は、引き合って六角にすき間なく並ぶ。向きの違う並びが出会う所には、5 個や 7 個の隣を持つ泡の列（転位）や空きが残り、並べ直さない限り消えない。金属の結晶の模型として使われる（Bragg と Nye 1947）。泡どうしの力は短い距離の押し合いと弱い引き合いで近似し、落ち着くまで動かす。初めの並びの向きと空きは乱数。泡の下半分は黒い水の中のつやのある面で代用する",
    inputs: &[
        input("bubble", "泡の直径", "mm", 2.2, 1.2, 6.0),
        input("grains", "並びの向きの数", "1", 4.0, 1.0, 12.0),
        input("holes", "抜けた泡", "%", 0.8, 0.0, 10.0),
        input("film", "膜の厚さ", "nm", 420.0, 20.0, 2000.0),
        input("seed", "並びの種", "1", 1.0, 0.0, 999.0),
        BACKDROP,
    ],
    duration: None,
    view: View::new([0.0, 0.128, 0.03], [0.0, 0.012, 0.002], 36.0, Light::Void),
    build: bubble_raft,
};
