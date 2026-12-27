//! Grains that sort themselves when shaken, and grains that block their own way.

use std::collections::HashMap;
use std::f64::consts::PI;

use echo_core::math::Mat3;
use echo_core::rng::Rng;
use echo_light::geometry::HerdCopy;
use echo_light::integrator::extended::ScalarField;
use echo_light::integrator::extended::grain::Pattern;

use super::{glass, medium};
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{Kit, fractal, grain, term};
use crate::surfaces::{bare, layer};
use crate::{Cx, Parts, Placement, rgb, stuff};

/// Hard balls in a jar.
pub(super) struct Jar {
    pub(super) p: Vec<V>,
    pub(super) r: Vec<f64>,
    /// Inner radius, m.
    wide: f64,
    cell: f64,
    boxes: HashMap<[i32; 3], Vec<u32>>,
    rng: Rng,
    draws: u32,
}

impl Jar {
    fn key(&self, p: V) -> [i32; 3] {
        [p.x, p.y, p.z].map(|x| (x / self.cell).floor() as i32)
    }

    /// Whether a ball can be at `p`.
    fn free(&self, i: usize, p: V) -> bool {
        let r = self.r[i];
        if p.y < r || p.x.hypot(p.z) > self.wide - r {
            return false;
        }
        // Large balls are not in the boxes but at the head of the list.
        let hits = |j: usize| j != i && (self.p[j] - p).norm() < r + self.r[j];
        if (0..self.r.len().min(LARGE)).any(hits) {
            return false;
        }
        let far = ((r + 0.5 * self.cell) / self.cell).ceil() as i32;
        let c = self.key(p);
        for dx in -far..=far {
            for dy in -far..=far {
                for dz in -far..=far {
                    if let Some(list) = self.boxes.get(&[c[0] + dx, c[1] + dy, c[2] + dz]) {
                        if list.iter().any(|&j| hits(j as usize)) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    fn put(&mut self, i: usize, p: V) {
        if i >= LARGE {
            let (a, b) = (self.key(self.p[i]), self.key(p));
            if a != b {
                if let Some(l) = self.boxes.get_mut(&a) {
                    l.retain(|&j| j != i as u32);
                }
                self.boxes.entry(b).or_default().push(i as u32);
            }
        }
        self.p[i] = p;
    }

    /// Lets everything sink: a move by chance counts only if it goes down and hits nothing.
    fn settle(&mut self, sweeps: usize) {
        let n = self.p.len();
        let mut order: Vec<usize> = (0..n).collect();
        for sweep in 0..sweeps {
            if sweep % 6 == 0 {
                order.sort_by(|&a, &b| {
                    (self.p[a].y - self.r[a]).total_cmp(&(self.p[b].y - self.r[b]))
                });
            }
            let size = self.cell * if sweep * 3 < sweeps * 2 { 0.35 } else { 0.1 };
            for &i in &order {
                self.draws = self.draws.wrapping_add(1);
                let u = |k| self.rng.uniform_f64(self.draws, i as u32, k);
                let a = 2.0 * PI * u(0);
                let side = size * u(1);
                let p = self.p[i] + v(side * a.cos(), -size * u(2), side * a.sin());
                if self.free(i, p) {
                    self.put(i, p);
                }
            }
        }
    }

    /// One shake: all rise by `lift` and fall again.
    fn shake(&mut self, lift: f64) {
        for i in 0..self.p.len() {
            let p = self.p[i] + v(0.0, lift, 0.0);
            self.put(i, p);
        }
        self.settle(34);
    }
}

/// Number of large balls; they come first in the list.
const LARGE: usize = 7;

/// Jar with the large balls at the bottom, after some shakes.
pub(super) fn shaken(
    (small, large): (f64, f64),
    wide: f64,
    beans: usize,
    lift: f64,
    shakes: usize,
    seed: u64,
) -> Jar {
    let rng = Rng::new(seed, 0xB4A2);
    let mut jar = Jar {
        p: Vec::new(),
        r: Vec::new(),
        wide,
        cell: 2.0 * small * 1.06,
        boxes: HashMap::new(),
        rng,
        draws: 0,
    };
    for i in 0..LARGE {
        // One in the middle and the others around it, on the floor; what does not fit goes on top.
        let ring = (wide - large) * 0.985;
        let around = ((PI / (large / ring).min(1.0).asin()) as usize).clamp(1, 6);
        let (layer, k) = if i == 0 {
            (0, 0)
        } else {
            ((i - 1) / around, (i - 1) % around)
        };
        let a = 2.0 * PI * k as f64 / around as f64 + 0.6 * layer as f64;
        let middle = i == 0 && ring > 2.0 * large;
        let q = if middle { 0.0 } else { ring };
        let extra = f64::from(u8::from(i == 0 && !middle)) * 2.2 * large * (6.0 / around as f64);
        jar.p.push(v(
            q * a.cos(),
            large * (1.0 + 2.02 * layer as f64) + extra,
            q * a.sin(),
        ));
        jar.r
            .push(large * (0.94 + 0.06 * rng.uniform_f64(i as u32, 1, 0)));
    }
    // Beans rain in layer by layer from above.
    let gap = 2.0 * small * 1.12;
    let m = (wide / gap) as i32;
    let mut y = small;
    while jar.p.len() < LARGE + beans {
        for i in -m..=m {
            for j in -m..=m {
                if jar.p.len() == LARGE + beans {
                    break;
                }
                let k = jar.p.len();
                let r = small * (0.9 + 0.1 * rng.uniform_f64(k as u32, 2, 0));
                let p = v(f64::from(i) * gap, y, f64::from(j) * gap);
                jar.r.push(r);
                jar.p.push(p);
                if jar.free(k, p) {
                    let key = jar.key(p);
                    jar.boxes.entry(key).or_default().push(k as u32);
                } else {
                    jar.r.pop();
                    jar.p.pop();
                }
            }
        }
        y += gap;
    }
    jar.settle(170);
    for _ in 0..shakes {
        jar.shake(lift);
    }
    jar
}

pub(super) fn brazil_nut(cx: &Cx) -> Result<Parts, String> {
    let seed = cx.count("seed") as u64;
    let (small, wide) = (0.0036, 0.036);
    let large = 0.5e-3 * cx.get("large");
    let shakes = (3.0 * cx.time).floor() as usize;
    let jar = shaken(
        (small, large),
        wide,
        cx.count("beans"),
        1e-3 * cx.get("lift"),
        shakes.min(90),
        seed,
    );
    let rng = Rng::new(seed, 0xB0D1);
    let base = 0.004;
    // Soy beans: nearly round, with a dark eye. Nuts: a smooth shell with a pale foot.
    let bean = |seed: u64| {
        let mut s = Surf::lathe(
            &(0..=20)
                .map(|i| {
                    let a = PI * f64::from(i) / 20.0;
                    (if i % 20 == 0 { 0.0 } else { a.sin() }, -a.cos())
                })
                .collect::<Vec<_>>(),
            32,
        );
        s.map(|p| {
            let k = 1.0 + 0.03 * noise(seed, p * 1.4, 2);
            v(p.x * k * 0.93, p.y * k, p.z * k * 0.96)
        });
        s
    };
    let nut = |foot: bool| {
        let mut s = Surf::default();
        let profile: Vec<(f64, f64)> = (0..=48)
            .map(|i| {
                let a = PI * f64::from(i) / 48.0;
                // Blunt foot and a slight point on top.
                let y = -a.cos();
                let tip = 0.06 * ((y - 0.75) / 0.25).max(0.0).powi(2);
                let y = y.max(-0.86);
                (if i % 48 == 0 { 0.0 } else { a.sin() }, y + tip)
            })
            .collect();
        let whole = Surf::lathe(&profile, 72);
        for t in &whole.t {
            let p = t.map(|i| whole.v[i as usize]);
            let low = p.iter().all(|q| {
                let a = q.z.atan2(q.x);
                q.y < -0.62 + 0.05 * noise(3, v(2.0 * a.cos(), 2.0 * a.sin(), 0.0), 3)
            });
            if low == foot {
                let k = s.v.len() as u32;
                s.v.extend(p.map(|q| q * 0.98));
                s.push(k, k + 1, k + 2);
            }
        }
        s
    };
    let beans = vec![
        shared(bean(1), true)?,
        shared(bean(2), true)?,
        shared(bean(3), true)?,
    ];
    let turn = |i: usize| -> Mat3<f64> {
        let u = |k| rng.uniform_f64(i as u32, 5, k);
        upright(v(u(0) - 0.5, u(1) - 0.35, u(2) - 0.5), 2.0 * PI * u(3))
    };
    let copy = |i: usize, mesh: u32| HerdCopy {
        mesh,
        rotation: turn(i),
        scale: jar.r[i],
        position: jar.p[i] + v(0.0, base, 0.0),
    };
    let small_ones: Vec<HerdCopy> = (LARGE..jar.p.len())
        .map(|i| copy(i, i as u32 % 3))
        .collect();
    let nuts: Vec<HerdCopy> = (0..LARGE).map(|i| copy(i, 0)).collect();
    let skin = |tones: &[[f64; 3]], size: [f64; 3], alpha: f64, s: u32| {
        Kit {
            tones: tones.iter().map(|&c| rgb::reflectance(c)).collect(),
            tone: grain(
                0.5,
                (0.0, 1.0),
                vec![
                    fractal(size, 4, 0.45, s),
                    term(Pattern::GrainTone, 40.0, 0.3, s + 1),
                    term(Pattern::GrainTone, 40.0, -0.3, s + 2),
                ],
            ),
            index: 1.5,
            alpha: grain(alpha, (0.1, 0.8), vec![fractal([0.3; 3], 3, 0.06, s + 3)]),
            relief: None,
            through: 0.0,
            lying: false,
        }
        .made()
    };
    let top = 0.118;
    let t = 0.0022;
    let w = wide + 2e-4;
    // Thin clear plastic between a glass foot and a glass rim. Light goes straight through the wall.
    let wall = Surf::lathe(&[(w, 0.5 * base), (w, top)], 160);
    let mut ends = Surf::lathe(
        &[
            (0.0, 0.0),
            (w + t - 0.002, 0.0),
            (w + t, 0.002),
            (w + t, base + 0.001),
            (w + 0.3 * t, base + 0.0025),
            (w + 2e-4, base + 0.001),
            (w - 0.001, base - 2e-4),
            (0.0, base - 2e-4),
        ],
        160,
    );
    ends.add(Surf::grid(160, 16, true, |u, q| {
        let (s, c) = (2.0 * PI * u).sin_cos();
        let (b, a) = (-2.0 * PI * q).sin_cos();
        let d = w + 0.0012 * a;
        v(d * c, top - 0.0016 * b, -d * s)
    }));
    // A wall as thin as this sends light on in its old direction: one surface stands for both faces.
    let clear = bare(vec![layer(|_| 1.52, ScalarField::Uniform(0.0011))]);
    Ok(vec![
        herd(
            beans,
            small_ones,
            skin(
                &[[0.5, 0.35, 0.15], [0.68, 0.52, 0.27], [0.76, 0.63, 0.38]],
                [0.8; 3],
                0.42,
                941,
            )?,
        ),
        herd(
            vec![shared(nut(false), true)?],
            nuts.clone(),
            // Stripes run from the foot to the tip.
            skin(
                &[[0.17, 0.065, 0.025], [0.33, 0.15, 0.06], [0.42, 0.21, 0.09]],
                [0.12, 1.6, 0.12],
                0.3,
                951,
            )?,
        ),
        herd(
            vec![shared(nut(true), true)?],
            nuts,
            skin(
                &[[0.42, 0.29, 0.17], [0.58, 0.43, 0.28]],
                [0.15; 3],
                0.6,
                961,
            )?,
        ),
        wall.with(clear)?,
        ends.with(medium(glass::pane(), None))?,
    ]
    .into())
}

/// Discs in the plane of a flat hopper: centres, speeds, radii.
pub(crate) struct Flat {
    pub(crate) p: Vec<[f64; 2]>,
    pub(crate) u: Vec<[f64; 2]>,
    spin: Vec<f64>,
    pub(super) turn: Vec<f64>,
    pub(crate) r: Vec<f64>,
    pub(crate) m: Vec<f64>,
    /// Wall pieces from one point to the other.
    walls: Vec<([f64; 2], [f64; 2])>,
    mu: f64,
    g: f64,
    /// Slip kept in each contact: neighbour, or the number of the balls plus that of a wall.
    pub(crate) slip: Vec<Vec<(u32, f64)>>,
    near: Vec<Vec<u32>>,
    age: usize,
}

impl Flat {
    /// Damping of a contact over √(K m).
    pub(crate) const DAMP: f64 = 0.45;
    /// Spring of a contact, N/m: soft enough for long steps, dents stay near a hundredth of a ball.
    const K: f64 = 2500.0;
    pub(crate) const DT: f64 = 4.0e-5;

    fn neighbours(&mut self) {
        let big = self.r.iter().copied().fold(0.0, f64::max);
        let cell = 2.4 * big;
        let mut map: HashMap<(i32, i32), Vec<u32>> = HashMap::new();
        let key = |p: [f64; 2]| ((p[0] / cell).floor() as i32, (p[1] / cell).floor() as i32);
        for (i, p) in self.p.iter().enumerate() {
            map.entry(key(*p)).or_default().push(i as u32);
        }
        for (i, p) in self.p.iter().enumerate() {
            let c = key(*p);
            let mut list = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for &j in map.get(&(c.0 + dx, c.1 + dy)).into_iter().flatten() {
                        let q = self.p[j as usize];
                        if (j as usize) > i && (q[0] - p[0]).hypot(q[1] - p[1]) < cell {
                            list.push(j);
                        }
                    }
                }
            }
            // The order of the map does not matter: the list is sorted.
            list.sort_unstable();
            self.near[i] = list;
        }
    }

    /// Force of a contact along `n` (from the other body to this one) and the kept slip.
    fn push(
        &self,
        dent: f64,
        n: [f64; 2],
        u: [f64; 2],
        roll: f64,
        m: f64,
        slip: f64,
    ) -> ([f64; 2], f64, f64) {
        let t = [-n[1], n[0]];
        let un = u[0] * n[0] + u[1] * n[1];
        let ut = u[0] * t[0] + u[1] * t[1] + roll;
        let damp = Self::DAMP * (Self::K * m).sqrt();
        let f = (Self::K * dent - damp * un).max(0.0);
        let mut slip = slip + ut * Self::DT;
        let mut ft = -0.8 * Self::K * slip - 0.5 * damp * ut;
        let most = self.mu * f;
        if ft.abs() > most {
            ft = ft.signum() * most;
            slip = -ft / (0.8 * Self::K);
        }
        ([f * n[0] + ft * t[0], f * n[1] + ft * t[1]], ft, slip)
    }

    pub(crate) fn step(&mut self) {
        if self.age % 40 == 0 {
            self.neighbours();
        }
        self.age += 1;
        let n = self.p.len();
        let mut f: Vec<[f64; 2]> = self.m.iter().map(|m| [0.0, -m * self.g]).collect();
        let mut torque = vec![0.0; n];
        let mut slips: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n];
        let kept =
            |list: &[(u32, f64)], k: u32| list.iter().find(|s| s.0 == k).map_or(0.0, |s| s.1);
        for i in 0..n {
            for &j in &self.near[i] {
                let k = j as usize;
                let d = [self.p[i][0] - self.p[k][0], self.p[i][1] - self.p[k][1]];
                let reach = self.r[i] + self.r[k];
                let l2 = d[0] * d[0] + d[1] * d[1];
                if l2 >= reach * reach || l2 <= 0.0 {
                    continue;
                }
                let l = l2.sqrt();
                let u = [self.u[i][0] - self.u[k][0], self.u[i][1] - self.u[k][1]];
                let roll = -(self.spin[i] * self.r[i] + self.spin[k] * self.r[k]);
                let (a, ft, s) = self.push(
                    reach - l,
                    [d[0] / l, d[1] / l],
                    u,
                    roll,
                    0.5 * self.m[i],
                    kept(&self.slip[i], j),
                );
                slips[i].push((j, s));
                f[i] = [f[i][0] + a[0], f[i][1] + a[1]];
                f[k] = [f[k][0] - a[0], f[k][1] - a[1]];
                torque[i] -= ft * self.r[i];
                torque[k] -= ft * self.r[k];
            }
            for (w, (a, b)) in self.walls.iter().enumerate() {
                let e = [b[0] - a[0], b[1] - a[1]];
                let q = [self.p[i][0] - a[0], self.p[i][1] - a[1]];
                let s = ((q[0] * e[0] + q[1] * e[1]) / (e[0] * e[0] + e[1] * e[1])).clamp(0.0, 1.0);
                let d = [q[0] - s * e[0], q[1] - s * e[1]];
                let l = d[0].hypot(d[1]);
                if l >= self.r[i] || l <= 0.0 {
                    continue;
                }
                let key = (n + w) as u32;
                let (a, ft, s) = self.push(
                    self.r[i] - l,
                    [d[0] / l, d[1] / l],
                    self.u[i],
                    -self.spin[i] * self.r[i],
                    self.m[i],
                    kept(&self.slip[i], key),
                );
                slips[i].push((key, s));
                f[i] = [f[i][0] + a[0], f[i][1] + a[1]];
                torque[i] -= ft * self.r[i];
            }
        }
        self.slip = slips;
        for i in 0..n {
            let q = Self::DT / self.m[i];
            // A ball rolls with 2/5 m r².
            let j = Self::DT / (0.4 * self.m[i] * self.r[i] * self.r[i]);
            self.spin[i] = (self.spin[i] + torque[i] * j) * (1.0 - 2.0 * Self::DT);
            #[allow(clippy::needless_range_loop)]
            for k in 0..2 {
                self.u[i][k] += f[i][k] * q;
                self.p[i][k] += self.u[i][k] * Self::DT;
            }
            self.turn[i] += self.spin[i] * Self::DT;
        }
    }

    /// Largest speed of the balls above `y`.
    #[cfg(test)]
    pub(super) fn fastest(&self, y: f64) -> f64 {
        self.p
            .iter()
            .zip(&self.u)
            .filter(|(p, _)| p[1] > y)
            .map(|(_, u)| u[0].hypot(u[1]))
            .fold(0.0, f64::max)
    }
}

/// Measures of the hopper, m: height of the mouth, half width of the shaft, top.
pub(crate) const MOUTH: f64 = 0.135;
const SHAFT: f64 = 0.085;
const TOP: f64 = 0.38;

/// Hopper with a mouth of the width `gap` (m) after `time` seconds. The mouth opens at time 0, when the balls
/// have come to rest.
pub(super) fn hopper(
    gap: f64,
    d: f64,
    count: usize,
    mu: f64,
    g: f64,
    time: f64,
    seed: u64,
) -> Flat {
    let rng = Rng::new(seed, 0x40FF);
    let half = 0.5 * gap;
    let rise = MOUTH + (SHAFT - half) * 1.1;
    let walls = vec![
        ([-half, MOUTH], [-SHAFT, rise]),
        ([half, MOUTH], [SHAFT, rise]),
        ([-SHAFT, rise], [-SHAFT, TOP + 1.0]),
        ([SHAFT, rise], [SHAFT, TOP + 1.0]),
        // Tray below.
        ([-0.12, 0.012], [0.12, 0.012]),
        ([-0.12, 0.0], [-0.12, 0.08]),
        ([0.12, 0.0], [0.12, 0.08]),
        // Slide that closes the mouth.
        ([-half, MOUTH], [half, MOUTH]),
    ];
    let mut s = Flat {
        p: Vec::new(),
        u: vec![[0.0; 2]; count],
        spin: vec![0.0; count],
        turn: vec![0.0; count],
        r: Vec::new(),
        m: Vec::new(),
        walls,
        mu,
        g,
        slip: vec![Vec::new(); count],
        near: vec![Vec::new(); count],
        age: 0,
    };
    let mut y = MOUTH + 0.55 * d;
    let mut row = 0;
    while s.p.len() < count {
        let room = if y < rise + 0.5 * d {
            half + (y - MOUTH) / 1.1 - 0.75 * d
        } else {
            SHAFT - 0.55 * d
        };
        let n = (room.max(0.0) * 2.0 / (1.06 * d)).floor() as usize;
        for i in 0..=n {
            if s.p.len() == count {
                break;
            }
            let k = s.p.len() as u32;
            let x = if n == 0 {
                0.0
            } else {
                -room + 2.0 * room * i as f64 / n as f64
            };
            let r = 0.5 * d * (0.93 + 0.1 * rng.uniform_f64(k, 0, 0));
            s.p.push([x + 0.02 * d * (rng.uniform_f64(k, 0, 1) - 0.5), y]);
            s.r.push(r);
            s.m.push(2500.0 * 4.0 / 3.0 * PI * r.powi(3));
        }
        y += 1.06 * d;
        row += 1;
        debug_assert!(row < 10_000);
    }
    for _ in 0..(0.35 / Flat::DT) as usize {
        s.step();
    }
    s.walls.pop();
    for _ in 0..(time / Flat::DT).round() as usize {
        s.step();
    }
    s
}

/// The hopper of the entry at `time`.
pub(crate) fn running(cx: &Cx, time: f64) -> Result<Flat, String> {
    let d = 1e-3 * cx.get("bead");
    Ok(hopper(
        d * cx.get("outlet"),
        d,
        cx.count("count"),
        cx.get("friction") * cx.si("continuum.granular.friction.scale")?,
        cx.si("env.planet.surface_gravity")?,
        time,
        cx.count("seed") as u64,
    ))
}

pub(super) fn hopper_arch(cx: &Cx) -> Result<Parts, String> {
    let d = 1e-3 * cx.get("bead");
    let gap = d * cx.get("outlet");
    let s = running(cx, cx.time)?;
    let half = 0.5 * gap;
    let rise = MOUTH + (SHAFT - half) * 1.1;
    let deep = 0.52 * d;
    let ball = shared(
        Surf::lathe(
            &(0..=32)
                .map(|i| {
                    let a = PI * f64::from(i) / 32.0;
                    (if i % 32 == 0 { 0.0 } else { a.sin() }, -a.cos())
                })
                .collect::<Vec<_>>(),
            48,
        ),
        true,
    )?;
    let mut lists: Vec<Vec<HerdCopy>> = vec![Vec::new(); 4];
    let rng = Rng::new(9, 0xC010);
    for (i, (p, r)) in s.p.iter().zip(&s.r).enumerate() {
        let u = rng.uniform_f64(i as u32, 0, 0);
        let k = if u < 0.4 {
            0
        } else {
            1 + ((u - 0.4) / 0.2) as usize
        };
        lists[k.min(3)].push(HerdCopy {
            mesh: 0,
            rotation: upright(v(s.turn[i].sin(), s.turn[i].cos(), 0.3), 0.0),
            scale: *r,
            position: v(p[0], p[1], 0.0),
        });
    }
    // Wooden sides of the hopper: thick strips whose inner faces are the walls.
    let slab = |a: [f64; 2], b: [f64; 2], out: f64| {
        // `out` is the thickness to the right of the way from a to b.
        let e = [b[0] - a[0], b[1] - a[1]];
        let l = e[0].hypot(e[1]);
        let n = [e[1] / l * out, -e[0] / l * out];
        let mut p = vec![a, [a[0] + n[0], a[1] + n[1]], [b[0] + n[0], b[1] + n[1]], b];
        let area: f64 = (0..4)
            .map(|i| p[i][0] * p[(i + 1) % 4][1] - p[(i + 1) % 4][0] * p[i][1])
            .sum();
        if area < 0.0 {
            p.reverse();
        }
        super::plate(&p, 2.0 * deep + 0.006)
    };
    let mut wood = Surf::default();
    let t = 0.012;
    wood.add(slab([-half, MOUTH], [-SHAFT, rise], -t));
    wood.add(slab([half, MOUTH], [SHAFT, rise], t));
    wood.add(slab([-SHAFT, rise], [-SHAFT, TOP], -t));
    wood.add(slab([SHAFT, rise], [SHAFT, TOP], t));
    // Tray and posts.
    let z = deep + 0.003;
    let bar = |a: V, b: V| Surf::block(a, b, 0.001);
    wood.add(bar(v(-0.132, 0.0, -z), v(0.132, 0.012, z)));
    for x in [-0.12 - t, 0.12] {
        wood.add(bar(v(x, 0.012, -z), v(x + t, 0.08, z)));
    }
    for x in [-SHAFT - 2.0 * t, SHAFT + t] {
        wood.add(bar(v(x, 0.08, -z - 0.014), v(x + t, TOP, -z + 0.004)));
    }
    wood.add(bar(v(-0.16, 0.0, -z - 0.05), v(0.16, 0.01, -z)));
    // Back board, pale so that the balls stand out.
    let back = bar(v(-0.135, 0.01, -z - 0.006), v(0.135, TOP, -deep));
    let paints = [
        [0.62, 0.61, 0.57],
        [0.03, 0.12, 0.33],
        [0.52, 0.07, 0.04],
        [0.62, 0.36, 0.04],
    ];
    let mut parts = vec![
        wood.with(stuff::oak(0.45, 971)?)?,
        back.with(stuff::pine(0.2, 975)?)?,
    ];
    for (k, list) in lists.into_iter().enumerate() {
        if !list.is_empty() {
            parts.push(herd(
                vec![ball.clone()],
                list,
                stuff::glaze(paints[k], 0.07, 981 + 4 * k as u32)?,
            ));
        }
    }
    // The front is turned to the window of the room.
    let (a, b) = 40f64.to_radians().sin_cos();
    Parts::from(parts).placed(&Placement {
        rotation: Mat3::from_rows([[b, 0.0, -a], [0.0, 1.0, 0.0], [a, 0.0, b]]),
        ..Placement::default()
    })
}
