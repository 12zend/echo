//! Static electricity: hair that stands on end, balloons that push each other away and pull paper.
//!
//! Terms: PH-07-001, PH-07-002, PH-07-004, PH-07-047

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::{ElectricCharge, Length, Quantity, Time};
use echo_em::circuits::electrostatic::induced_surface_charge;
use echo_em::electrostatics::field::{
    COULOMB_CONSTANT, coulomb_force, leakage_trajectory, sphere_surface_charge,
};
use echo_light::geometry::HerdCopy;
use rayon::prelude::*;

use super::text;
use crate::places::{herd, shared, upright};
use crate::shapes::{Surf, V, noise, v};
use crate::surfaces::matte;
use crate::{Cx, Parts, stuff};

const EPSILON_0: f64 = 8.854_187_818_8e-12;

/// Skull of the wig stand: middle and half axes.
const SKULL: (V, V) = (
    V {
        x: 0.0,
        y: 0.235,
        z: 0.0,
    },
    V {
        x: 0.075,
        y: 0.098,
        z: 0.093,
    },
);

/// A hair: a slender elastic rod with evenly spread charge that leaves the scalp upright.
struct Hair {
    root: V,
    out: V,
    nodes: Vec<V>,
    long: f64,
}

/// Mechanics of a hair per metre.
struct Strand {
    /// Bending stiffness, N m².
    stiff: f64,
    /// Weight, N/m.
    weight: f64,
    /// Charge, C/m.
    charge: f64,
}

/// Pieces of a hair.
const PIECES: usize = 12;

impl Hair {
    fn new(root: V, long: f64) -> Self {
        let q = root - SKULL.0;
        let a = SKULL.1;
        let out = v(q.x / (a.x * a.x), q.y / (a.y * a.y), q.z / (a.z * a.z)).normalized();
        Self {
            root,
            out,
            nodes: (0..=PIECES)
                .map(|i| root + out * (long * i as f64 / PIECES as f64))
                .collect(),
            long,
        }
    }

    /// Shape in balance in the field `e` (V/m), found from the tip down: the pull on all that hangs
    /// beyond a piece turns it, the elastic root holds it.
    fn settle(&mut self, s: &Strand, e: &impl Fn(V) -> V, rounds: usize) {
        let l = self.long / PIECES as f64;
        let mut way: Vec<V> = self
            .nodes
            .windows(2)
            .map(|w| (w[1] - w[0]).normalized())
            .collect();
        for _ in 0..rounds {
            // Force on the pieces beyond the joint.
            let mut pull = v(0.0, 0.0, 0.0);
            let mut beyond = vec![v(0.0, 0.0, 0.0); PIECES];
            for i in (0..PIECES).rev() {
                let middle = (self.nodes[i] + self.nodes[i + 1]) * 0.5;
                let f = (e(middle) * s.charge - v(0.0, s.weight, 0.0)) * l;
                beyond[i] = pull + f * 0.5;
                pull = pull + f;
            }
            // Every piece points along the sum of the pull and of the springs to its neighbours; this
            // is the least of `Σ EI (1 − t·t')/l − F·t l`.
            let k = s.stiff / (l * l);
            for i in 0..PIECES {
                // The scalp holds the first piece at half the distance.
                let before = if i == 0 { self.out * 2.0 } else { way[i - 1] };
                let mut sum = before * k + beyond[i];
                if i + 1 < PIECES {
                    sum = sum + way[i + 1] * k;
                }
                // Half steps keep it from swinging.
                let next = sum * (1.0 / sum.norm().max(1e-30));
                way[i] = (way[i] + next * 0.6).normalized();
            }
            let mut p = self.root;
            for (node, w) in self.nodes[1..].iter_mut().zip(&mut way) {
                p = p + *w * l;
                // The head is in the way: a hair slides over it.
                let q = p - SKULL.0;
                let a = SKULL.1;
                let depth =
                    ((q.x / a.x).powi(2) + (q.y / a.y).powi(2) + (q.z / a.z).powi(2)).sqrt();
                if depth < 1.015 {
                    p = SKULL.0 + q * (1.015 / depth.max(0.2));
                }
                // So are the shoulders of the stand.
                let neck = v(p.x, 0.0, p.z + 0.012);
                if p.y < 0.15 && neck.norm() < 0.052 {
                    p = p + neck.normalized() * (0.052 - neck.norm());
                }
                *node = p;
            }
        }
    }
}

/// Height of the line of the hair on the unit ball, towards the face `z = 1`.
fn hair_line(z: f64) -> f64 {
    -0.12 + z * if z > 0.0 { 0.86 } else { 0.45 }
}

/// Roots on the hairy part of the skull, spread evenly by the golden angle.
fn roots(count: usize) -> Vec<V> {
    let mut out = Vec::with_capacity(count);
    let all = count * 2;
    for i in 0..all {
        let y = 1.0 - 2.0 * (i as f64 + 0.5) / all as f64;
        let a = PI * (3.0 - 5f64.sqrt()) * i as f64;
        let r = (1.0 - y * y).sqrt();
        // Face to +z: the line of the hair runs over the forehead and behind the ears.
        let (x, z) = (r * a.sin(), r * a.cos());
        let line = if z > 0.0 {
            -0.12 + 0.86 * z
        } else {
            -0.12 + 0.45 * z
        };
        if y > line {
            let s = SKULL.1;
            out.push(SKULL.0 + v(x * s.x, y * s.y, z * s.z));
        }
    }
    out
}

/// Head of stiff white foam with a simple face, open at the neck.
fn stand() -> Surf {
    let bump = |x: f64, y: f64, at: [f64; 2], wide: [f64; 2]| {
        (-0.5 * ((x - at[0]) / wide[0]).powi(2) - 0.5 * ((y - at[1]) / wide[1]).powi(2)).exp()
    };
    let (c, a) = SKULL;
    let mut s = Surf::grid(220, 200, true, |u, w| {
        let t = 2.0 * PI * u;
        let (sin, cos) = t.sin_cos();
        // From the foot to the crown.
        let y = c.y + a.y - (c.y + a.y) * (1.0 - w).powf(1.35);
        // Half widths of the section: skull, jaw, neck, foot.
        let q = ((y - c.y) / a.y).clamp(-1.0, 1.0);
        let skull = (1.0 - q * q).max(0.0).sqrt();
        let smooth = |a: f64, b: f64, x: f64| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let neck = 0.041 + 0.03 * smooth(0.055, 0.0, y);
        let jaw = smooth(0.235, 0.13, y);
        let under = smooth(0.150, 0.112, y);
        let wide = if y > c.y {
            a.x * skull
        } else {
            (a.x - 0.020 * jaw) * (1.0 - under) + neck * under
        };
        let front = if y > c.y {
            a.z * skull
        } else {
            (a.z - 0.008 * jaw) * (1.0 - under) + (neck - 0.004) * under
        };
        let back = if y > c.y {
            a.z * skull
        } else {
            (a.z * skull.max(0.3)).max(neck + 0.006) * (1.0 - under) + (neck + 0.012) * under
        };
        let x = wide * sin;
        let mut z = if cos > 0.0 { front * cos } else { back * cos };
        if cos > 0.0 {
            // Brow, eyes, nose, lips and chin.
            let f = cos.powf(0.6);
            let side = x.abs();
            let slope = ((0.262 - y) / 0.052).clamp(0.0, 1.0);
            let nose = if (0.205..0.268).contains(&y) {
                0.021
                    * slope.powf(1.1)
                    * (-(x / (0.0065 + 0.006 * slope)).powi(2)).exp()
                    * smooth(0.204, 0.212, y)
            } else {
                0.0
            };
            z += f
                * (nose + 0.004 * bump(side, y, [0.024, 0.272], [0.016, 0.006])
                    - 0.011 * bump(side, y, [0.028, 0.250], [0.012, 0.009])
                    + 0.005 * bump(side, y, [0.028, 0.249], [0.009, 0.006])
                    + 0.006 * bump(side, y, [0.0, 0.187], [0.013, 0.0042])
                    + 0.006 * bump(side, y, [0.0, 0.177], [0.011, 0.0042])
                    - 0.004 * bump(side, y, [0.0, 0.182], [0.016, 0.0016])
                    + 0.008 * bump(side, y, [0.0, 0.153], [0.014, 0.010]));
        }
        v(x, y.max(0.0), z)
    });
    // Ears.
    for m in [-1.0, 1.0] {
        s.add(Surf::grid(40, 24, true, |u, w| {
            let (sin, cos) = (2.0 * PI * u).sin_cos();
            let (t, d) = (PI * (w - 0.5)).sin_cos();
            v(
                m * (0.0735 + 0.006 * d * cos * m),
                0.232 + 0.029 * t,
                -0.008 - 0.016 * d * sin,
            )
        }));
    }
    s
}

pub(super) fn static_hair(cx: &Cx) -> Result<Parts, String> {
    // Thickness 75 µm, E = 4 GPa, 1300 kg/m³ (usual values of fine human hair; unverified).
    let (d, young, density) = (75e-6f64, 4e9, 1300.0);
    let gravity = cx.si("env.planet.surface_gravity")?;
    let count = cx.count("count");
    let wide = 0.5e-3 * cx.get("drawn");
    let long = 1e-2 * cx.get("length");
    // The charge leaks away through the air and over the skin of the hair, `dQ/dt = −Q σ/ε0`.
    let start = ElectricCharge::new(1e-9 * cx.get("charge"));
    let total = if cx.time > 0.0 {
        let leak = EPSILON_0 / cx.get("leak").max(0.1);
        leakage_trajectory(start, Quantity::new(leak), 1.0, Time::new(cx.time), 200)
            .map_err(text)?
            .last()
            .map_or(0.0, |s| s.charge.value())
    } else {
        start.value()
    };
    let strand = Strand {
        stiff: young * PI * d.powi(4) / 64.0,
        weight: density * PI * 0.25 * d * d * gravity,
        charge: total / (count as f64 * long),
    };
    let rng = Rng::new(cx.count("seed") as u64, 0x4A12);
    // A hair in twenty or so stands for its neighbours while the field is worked out.
    let guides = roots(240);
    let mut few: Vec<Hair> = guides.iter().map(|&r| Hair::new(r, long)).collect();
    let q = total / (few.len() * PIECES) as f64;
    let blur = 0.012f64;
    let sum = |list: &[V], p: V| {
        list.iter().fold(v(0.0, 0.0, 0.0), |e, s| {
            let d = p - *s;
            {
                let l2 = d.dot(d) + blur * blur;
                e + d * (COULOMB_CONSTANT * q / (l2 * l2.sqrt()))
            }
        })
    };
    let middles = |few: &[Hair]| -> Vec<V> {
        few.iter()
            .flat_map(|h| h.nodes.windows(2).map(|w| (w[0] + w[1]) * 0.5))
            .collect()
    };
    let rounds = 45;
    let mut charges = middles(&few);
    for _ in 0..rounds {
        few.par_iter_mut()
            .for_each(|h| h.settle(&strand, &|p| sum(&charges, p), 1));
        // The charges follow slowly, so that the whole head of hair comes to rest.
        charges
            .iter_mut()
            .zip(middles(&few))
            .for_each(|(a, b)| *a = *a + (b - *a) * 0.4);
    }
    // Table of the field for all other hairs.
    let (lo, n, h) = (v(-0.42, -0.12, -0.42), 43usize, 0.02);
    let table: Vec<V> = (0..n * n * n)
        .into_par_iter()
        .map(|i| {
            let k = v((i % n) as f64, (i / n % n) as f64, (i / (n * n)) as f64);
            sum(&charges, lo + k * h)
        })
        .collect();
    let field = |p: V| {
        let u = (p - lo) * (1.0 / h);
        let cell = [u.x, u.y, u.z].map(|a| (a.max(0.0) as usize).min(n - 2));
        let f = [
            u.x - cell[0] as f64,
            u.y - cell[1] as f64,
            u.z - cell[2] as f64,
        ]
        .map(|a| a.clamp(0.0, 1.0));
        let mut e = v(0.0, 0.0, 0.0);
        for c in 0..8usize {
            let b = [c & 1, c >> 1 & 1, c >> 2 & 1];
            let w: f64 = (0..3)
                .map(|a| if b[a] == 1 { f[a] } else { 1.0 - f[a] })
                .product();
            let i = cell[0] + b[0] + n * (cell[1] + b[1] + n * (cell[2] + b[2]));
            e = e + table[i] * w;
        }
        e
    };
    let hairs: Vec<Surf> = roots(count)
        .par_iter()
        .enumerate()
        .map(|(i, &root)| {
            let u = |k| rng.uniform_f64(i as u32, 0, k);
            let mut hair = Hair::new(root, long * (0.72 + 0.4 * u(0)));
            let n = |k| 0.35 * (u(k) + u(k + 3) - 1.0);
            hair.out = (hair.out + v(n(1), n(2), n(3))).normalized();
            // No two hairs carry the same.
            let own = Strand {
                charge: strand.charge * (0.55 + 0.9 * u(7)),
                ..strand
            };
            hair.settle(&own, &field, 70);
            // Smooth curve through the joints.
            let p = &hair.nodes;
            let at = |i: i64| p[i.clamp(0, PIECES as i64) as usize];
            let wave = 0.0012 * (u(8) - 0.5);
            let path: Vec<V> = (0..=3 * PIECES / 2)
                .map(|j| {
                    let x = j as f64 / 1.5;
                    let (i, t) = (x as i64, x.fract());
                    let (a, b, c, d) = (at(i - 1), at(i), at(i + 1), at(i + 2));
                    let bent = (b * 2.0
                        + (c - a) * t
                        + (a * 2.0 - b * 5.0 + c * 4.0 - d) * (t * t)
                        + (b * 3.0 - a - c * 3.0 + d) * (t * t * t))
                        * 0.5;
                    let s = (j as f64 * 0.7 + 6.0 * u(9)).sin();
                    bent + v(wave * s, 0.0, wave * (j as f64 * 0.5).cos()) * (j as f64 / 9.0)
                })
                .collect();
            Surf::tube(&path, 4, |i| {
                let end = 1.0 - 0.5 * (i as f64 / (path.len() - 1) as f64).powi(2);
                wide * end
            })
        })
        .collect();
    let mut tones = vec![Surf::default(); 3];
    for (i, h) in hairs.into_iter().enumerate() {
        tones[(3.0 * rng.uniform_f64(i as u32, 1, 0)) as usize].add(h);
    }
    // Most hairs lie close to the head and carry little: a cap in place of them.
    let cap = Surf::grid(180, 60, true, |u, w| {
        let t = 2.0 * PI * u;
        let (x, z) = t.sin_cos();
        // Down to the line of the hair in this direction.
        let (mut lo, mut hi) = (-0.9f64, 1.0f64);
        for _ in 0..30 {
            let y = 0.5 * (lo + hi);
            if y > hair_line(z * (1.0 - y * y).max(0.0).sqrt()) {
                hi = y;
            } else {
                lo = y;
            }
        }
        let y = hi.asin() + (0.5 * PI - hi.asin()) * w;
        let q = v(x * y.cos(), y.sin(), z * y.cos());
        let thick =
            1.0 + 0.045 * (6.0 * w).min(1.0) + 0.012 * noise(3, v(26.0 * u, 2.5 * w, 0.0), 3);
        SKULL.0 + v(q.x * SKULL.1.x, q.y * SKULL.1.y, q.z * SKULL.1.z) * thick
    });
    let mut primitives = vec![
        cap.round(stuff::fleece([0.13, 0.062, 0.027], 965)?)?,
        stand().round(stuff::plaster([0.83, 0.82, 0.79], 961)?)?,
    ];
    for (tone, colour) in tones.into_iter().zip([
        [0.30, 0.155, 0.065],
        [0.22, 0.105, 0.042],
        [0.40, 0.23, 0.105],
    ]) {
        if !tone.t.is_empty() {
            primitives.push(tone.round(crate::surfaces::coat(
                crate::rgb::reflectance(colour),
                "N-BK7",
                Vec::new(),
                0.25,
            )?)?);
        }
    }
    Ok(primitives.into())
}

/// Angle from the vertical at which two balloons hang from one hook, rad: weight, tension and Coulomb's
/// force between the middles, which must stay apart by two radii.
fn apart(charge: f64, weight: f64, hang: f64, r: f64) -> Result<f64, String> {
    let least = (r / hang).asin();
    let push = |a: f64| {
        let q = ElectricCharge::new(charge);
        coulomb_force(q, q, Length::new(2.0 * hang * a.sin()), 1.0, 2.0)
            .map(|f| f.value() - weight * a.tan())
            .map_err(text)
    };
    if push(least)? <= 0.0 {
        return Ok(least);
    }
    let (mut lo, mut hi) = (least, 0.5 * PI - 1e-6);
    for _ in 0..60 {
        let mid = 0.5 * (lo + hi);
        if push(mid)? > 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(0.5 * (lo + hi))
}

/// Field above the table at `(x, z)` under charges at `at`: the charge they call up in the table, by
/// images, over ε0. V/m, up.
fn below(at: &[V], charge: f64, x: f64, z: f64) -> Result<f64, String> {
    at.iter()
        .map(|c| {
            induced_surface_charge(
                ElectricCharge::new(charge),
                Length::new(c.y),
                Length::new((x - c.x).hypot(z - c.z)),
            )
            .map(|s| s.value().abs() / EPSILON_0)
            .map_err(text)
        })
        .sum()
}

/// Radius of a balloon, m.
const ROUND: f64 = 0.105;

/// Tissue paper, kg/m².
const PAPER: f64 = 0.020;

/// Field that lifts a piece of paper off the table: the charge `ε0 E` it takes up is pulled with
/// `ε0 E²/2` (half of the field is its own).
fn lifting(gravity: f64) -> f64 {
    (2.0 * PAPER * gravity / EPSILON_0).sqrt()
}

pub(super) fn charged_balloon(cx: &Cx) -> Result<Parts, String> {
    let gravity = cx.si("env.planet.surface_gravity")?;
    let r = ROUND;
    // Nylon and hair give rubber electrons: the balloons are negative.
    let charge = 1e-9 * cx.get("charge");
    let skin = sphere_surface_charge(ElectricCharge::new(charge), Length::new(r))
        .map_err(text)?
        .value()
        / EPSILON_0;
    if skin > 3e6 {
        return Err("この電気は空気の絶縁を破って逃げる".into());
    }
    let hang = 0.6;
    let weight = 1e-3 * cx.get("weight") * gravity;
    let angle = apart(charge, weight, hang, r)?;
    let hook = v(0.0, cx.get("height") * 1e-2 + r + hang * angle.cos(), 0.0);
    let (sin, cos) = angle.sin_cos();
    let middles = [-1.0, 1.0].map(|s| hook + v(s * hang * sin, -hang * cos, 0.0));
    let shape = Surf::lathe(
        &(0..=96)
            .map(|i| {
                // Round above, drawn out to the knot; `y` goes from the knot (−) to the crown.
                let t = PI * f64::from(i) / 96.0;
                let y = -t.cos();
                let q = t.sin() * (1.0 + 0.10 * y - 0.05 * y * y);
                let low = if y < 0.0 { 1.0 + 0.13 * y.powi(4) } else { 1.0 };
                (if i % 96 == 0 { 0.0 } else { r * q }, r * y * low)
            })
            .collect::<Vec<_>>(),
        160,
    );
    let tail = Surf::lathe(
        &[
            (0.0025, 0.0),
            (0.004, 0.003),
            (0.0022, 0.006),
            (0.0035, 0.010),
            (0.0085, 0.017),
            (0.0078, 0.0172),
            (0.0, 0.012),
        ],
        48,
    );
    let tones = [[0.62, 0.035, 0.03], [0.02, 0.16, 0.50]];
    let mut primitives = Vec::new();
    let mut strings = Surf::default();
    for (k, (&c, tone)) in middles.iter().zip(tones).enumerate() {
        // Hung by the knot: the axis of the balloon follows the string.
        let up = (hook - c).normalized();
        let turn = upright(up * -1.0, 0.0);
        let mut b = shape.clone();
        b.map(|p| turn.mul_vec(p) + c);
        let mut t = tail.clone();
        t.map(|p| turn.mul_vec(v(p.x, -(p.y + 1.125 * r), -p.z)) + c);
        b.add(t);
        primitives.push(b.round(stuff::glaze(tone, 0.07, 971 + 5 * k as u32)?)?);
        strings.add(Surf::tube(&[c + up * (1.13 * r + 0.004), hook], 8, |_| {
            5e-4
        }));
    }
    primitives.push(strings.round(matte([0.75, 0.74, 0.7]))?);
    // Bits of paper on the table; the field decides which of them jump, and when.
    let need = lifting(gravity);
    let rng = Rng::new(cx.count("seed") as u64, 0xC0F);
    let mut copies: Vec<Vec<HerdCopy>> = vec![Vec::new(); 3];
    let t = cx.time;
    for i in 0..cx.count("paper") as u32 {
        let u = |k| rng.uniform_f64(i, 0, k);
        // Strewn around the middle.
        let (q, a) = (0.21 * u(0).sqrt(), 2.0 * PI * u(1));
        let (x, z) = (1.4 * q * a.cos(), 0.8 * q * a.sin());
        let e = below(&middles, charge, x, z)?;
        let size = 0.0042 * (0.7 + 0.6 * u(2));
        let spin = 2.0 * PI * u(3);
        let tone = (3.0 * u(4)) as usize;
        let flat_up = v(0.10 * (u(5) - 0.5), 1.0, 0.10 * (u(6) - 0.5));
        // It has to come loose first: an even chance over 0.35 s.
        let start = 0.35 * u(7);
        let place = if e > need && t > start {
            let near = usize::from(
                (middles[1] - v(x, 0.0, z)).norm() < (middles[0] - v(x, 0.0, z)).norm(),
            );
            let c = middles[near];
            // Charge per area and mass per area stay; the field grows on the way up as from a point.
            let (mut p, mut u_) = (v(x, 0.0005, z), v(0.0, 0.0, 0.0));
            let dt = 1e-3;
            let steps = ((t - start) / dt) as usize;
            let mut stuck = None;
            // Per area, `ε0 E` at the start; drag of the air holds a flat bit at a few metres a second.
            let load = EPSILON_0 * e;
            for _ in 0..steps {
                let mut force = v(0.0, 0.0, 0.0);
                for m in &middles {
                    // The balloon pulls and its image under the table pushes.
                    let (d, b) = (*m - p, p - v(m.x, -m.y, m.z));
                    force = force
                        + (d * (1.0 / d.norm().powi(3)) + b * (1.0 / b.norm().powi(3)))
                            * (COULOMB_CONSTANT * charge);
                }
                // Its own image pulls it back while it is near the table.
                let own = 0.5 * load / EPSILON_0 * (-p.y / size).exp();
                let speed = u_.norm();
                let a = (force * load - v(0.0, own * load, 0.0) - u_ * (0.6 * 1.2 * speed))
                    * (1.0 / PAPER)
                    - v(0.0, gravity, 0.0);
                u_ = u_ + a * dt;
                p = p + u_ * dt;
                if (p - c).norm() < r * 1.004 {
                    stuck = Some((p - c).normalized());
                    break;
                }
                p.y = p.y.max(0.0005);
            }
            match stuck {
                Some(n) => {
                    // The balloon is drawn out a little towards the knot; below it is round.
                    let lean = v(u(8) - 0.5, u(9) - 0.5, u(10) - 0.5) * 0.7;
                    (surface_at(c, n, hook), (n + lean).normalized())
                }
                None => (p, v(u(8) - 0.5, 0.35, u(9) - 0.5).normalized()),
            }
        } else if e > 0.75 * need {
            // Nearly lifted: it stands on its edge, where the field pulls hardest.
            (
                v(x, 0.5 * size, z),
                v(spin.cos(), 0.15 * (u(5) - 0.5), spin.sin()),
            )
        } else {
            (v(x, 0.0004 + 0.0006 * u(11), z), flat_up)
        };
        copies[tone].push(HerdCopy {
            mesh: 0,
            rotation: upright(place.1, spin),
            scale: size,
            position: place.0,
        });
    }
    // Six-sided bits, a little bent.
    let bit = Surf::lathe(
        &[
            (0.0, 0.0),
            (0.5, 0.004),
            (0.86, 0.03),
            (0.86, 0.06),
            (0.5, 0.034),
            (0.0, 0.03),
        ],
        6,
    );
    let bit = shared(bit, false)?;
    for (list, tone) in
        copies
            .into_iter()
            .zip([[0.82, 0.81, 0.77], [0.80, 0.80, 0.80], [0.78, 0.72, 0.55]])
    {
        if !list.is_empty() {
            primitives.push(herd(vec![bit.clone()], list, matte(tone)));
        }
    }
    Ok(primitives.into())
}

/// Point of the balloon in the direction `n` from its middle.
fn surface_at(c: V, n: V, hook: V) -> V {
    // The same outline as the mesh, solved along the ray.
    let up = (c - hook).normalized();
    let r = ROUND;
    let y0 = n.dot(up);
    let mut y = y0;
    let mut q = 1.0;
    for _ in 0..30 {
        let s = (1.0 - y * y).max(0.0).sqrt() * (1.0 + 0.10 * y - 0.05 * y * y);
        let h = y * if y < 0.0 { 1.0 + 0.13 * y.powi(4) } else { 1.0 };
        q = s.hypot(h);
        y = (y + 0.5 * (y0 - h / q)).clamp(-1.0, 1.0);
    }
    c + n * (r * q + 0.0006)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Small angles: `4 k q² = 4 m g l² θ³ · l⁰`, that is `θ³ = k q² / (4 m g l²)`.
    #[test]
    fn balloons_hang_apart_as_in_the_textbook() {
        let (q, w, l) = (2e-8, 0.02, 1.0);
        let small = (COULOMB_CONSTANT * q * q / (4.0 * w * l * l)).cbrt();
        let a = apart(q, w, l, 1e-6).unwrap();
        assert!((a / small - 1.0).abs() < 0.01, "{a} {small}");
        // Without charge they lean against each other.
        assert!((apart(0.0, w, l, 0.1).unwrap() - 0.1f64.asin()).abs() < 1e-12);
    }

    #[test]
    fn paper_needs_a_field_of_a_few_hundred_kilovolts_per_metre() {
        let e = lifting(9.81);
        assert!((0.5 * EPSILON_0 * e * e / (PAPER * 9.81) - 1.0).abs() < 1e-12);
        assert!((1e5..6e5).contains(&e));
        // Straight under one charge: twice the field of the free charge.
        let at = [v(0.0, 0.2, 0.0)];
        let under = below(&at, 1e-6, 0.0, 0.0).unwrap();
        assert!((under / (2.0 * COULOMB_CONSTANT * 1e-6 / 0.04) - 1.0).abs() < 1e-9);
    }

    /// A light rod held level bends under its weight by `w l⁴ / 8 EI`.
    #[test]
    fn a_short_hair_bends_like_a_beam() {
        let mut h = Hair::new(SKULL.0 + v(SKULL.1.x, 0.0, 0.0), 0.02);
        let s = Strand {
            stiff: 2.5e-9,
            weight: 3.6e-5,
            charge: 0.0,
        };
        h.settle(&s, &|_| v(0.0, 0.0, 0.0), 4000);
        let sag = h.root.y - h.nodes[PIECES].y;
        let beam = s.weight * h.long.powi(4) / (8.0 * s.stiff);
        assert!((sag / beam - 1.0).abs() < 0.12, "{sag} {beam}");
        // With a pull along the field that beats the weight it stands up.
        let charged = Strand { charge: 1e-9, ..s };
        let mut h = Hair::new(SKULL.0 + v(0.0, SKULL.1.y, 0.0), 0.2);
        h.settle(&charged, &|_| v(0.0, 1e5, 0.0), 500);
        assert!(h.nodes[PIECES].y - h.root.y > 0.19);
    }
}
