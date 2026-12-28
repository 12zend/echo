//! Ketchup from a bottle: it flows only where its weight shears it harder than its yield stress.
//!
//! Terms: PH-05-076

use std::f64::consts::PI;

use echo_core::rng::Rng;
use rayon::prelude::*;

use crate::shapes::{Surf, V, noise, v};
use crate::stuff::{self, Kit, fractal, grain};
use crate::{Cx, Parts, rgb};

/// Density of ketchup, kg/m³, and its surface tension, N/m (typical values, unverified).
const DENSITY: f64 = 1140.0;
const TENSION: f64 = 0.05;

/// Heights of a paste on a flat plate, square cells.
#[derive(Debug, Clone)]
pub(super) struct Heap {
    pub(super) n: usize,
    pub(super) cell: f64,
    pub(super) h: Vec<f64>,
}

impl Heap {
    pub(super) fn new(n: usize, wide: f64) -> Self {
        Self {
            n,
            cell: wide / n as f64,
            h: vec![0.0; n * n],
        }
    }

    /// Middle of the cell `i`, from the middle of the plate.
    pub(super) fn place(&self, i: usize) -> (f64, f64) {
        let at = |k: usize| (k as f64 + 0.5 - 0.5 * self.n as f64) * self.cell;
        (at(i % self.n), at(i / self.n))
    }

    pub(super) fn volume(&self) -> f64 {
        self.h.iter().sum::<f64>() * self.cell * self.cell
    }

    /// Mean over a square of `2 r + 1` cells, twice: the form without its folds.
    fn smooth(&self, r: usize) -> Vec<f64> {
        let n = self.n;
        let mut a = self.h.clone();
        if r == 0 {
            return a;
        }
        for _ in 0..2 {
            for turn in 0..2 {
                let of = |i: usize, j: usize| if turn == 0 { j * n + i } else { i * n + j };
                let mut b = vec![0.0; n * n];
                for j in 0..n {
                    let mut sum: f64 = (0..=r).map(|i| a[of(i, j)]).sum();
                    for i in 0..n {
                        b[of(i, j)] = sum / (2 * r + 1) as f64;
                        sum += if i + r + 1 < n {
                            a[of(i + r + 1, j)]
                        } else {
                            0.0
                        };
                        sum -= if i >= r { a[of(i - r, j)] } else { 0.0 };
                    }
                }
                a = b;
            }
        }
        a
    }

    /// Lets the paste creep until it rests: a layer `h` deep on a rough plate flows where `ρ g h |∇s|`, the
    /// shear at its foot, is more than the yield stress; `hold` is `τ / ρ g` in m. Only the resting shape
    /// counts, so the speed is that which the grid allows. `folds` cells are smoothed over for the slope.
    pub(super) fn settle(&mut self, hold: f64, folds: usize, steps: usize) {
        let n = self.n;
        for _ in 0..steps {
            let s = self.smooth(folds);
            let high = self.h.iter().copied().fold(1e-6, f64::max);
            let h = &self.h;
            // Flux through the faces towards +x and +z, in units of a cell and step.
            let flux = |i: usize, j: usize, along: usize| -> f64 {
                let (a, step, side) = (j * n + i, [1, n][along], [n, 1][along]);
                if [i, j][along] + 1 >= n || [i, j][1 - along] == 0 || [i, j][1 - along] + 1 >= n {
                    return 0.0;
                }
                let b = a + step;
                let down = (s[a] - s[b]) / self.cell;
                let cross =
                    0.25 * (s[a + side] + s[b + side] - s[a - side] - s[b - side]) / self.cell;
                let slope = down.hypot(cross);
                let deep = if down > 0.0 { h[a] } else { h[b] };
                let more = deep * slope - hold;
                if more <= 0.0 {
                    return 0.0;
                }
                0.2 * deep * more / (high * high) * down / slope * self.cell
            };
            let f: Vec<[f64; 2]> = (0..n * n)
                .into_par_iter()
                .with_min_len(4096)
                .map(|k| [flux(k % n, k / n, 0), flux(k % n, k / n, 1)])
                .collect();
            for j in 0..n {
                for i in 0..n {
                    let k = j * n + i;
                    let into = if i > 0 { f[k - 1][0] } else { 0.0 }
                        + if j > 0 { f[k - n][1] } else { 0.0 };
                    self.h[k] += into - f[k][0] - f[k][1];
                }
            }
        }
    }

    /// Rounds off what surface tension can move: where the curvature `κ` presses with `γ κ` more than twice the
    /// yield stress.
    fn round_off(&mut self, tau: f64, steps: usize) {
        let n = self.n;
        let most = 2.0 * tau / TENSION * self.cell * self.cell;
        for _ in 0..steps {
            let h = self.h.clone();
            for j in 1..n - 1 {
                for i in 1..n - 1 {
                    let k = j * n + i;
                    if h[k] <= 0.0 {
                        continue;
                    }
                    let bend = h[k - 1] + h[k + 1] + h[k - n] + h[k + n] - 4.0 * h[k];
                    let more = bend.abs() - most;
                    if more > 0.0 {
                        self.h[k] = (h[k] + 0.2 * more * bend.signum()).max(0.0);
                    }
                }
            }
        }
    }

    /// Lays a rope of the radius `a` over what is there, with its middle at `(x, z)`.
    fn lay(&mut self, x: f64, z: f64, a: f64) {
        let near: Vec<(usize, f64)> = (0..self.h.len())
            .filter_map(|k| {
                let (p, q) = self.place(k);
                let d = (p - x).hypot(q - z);
                (d < a).then_some((k, d))
            })
            .collect();
        let under = near.iter().map(|k| self.h[k.0]).sum::<f64>() / near.len().max(1) as f64;
        // It sinks a little into the paste below.
        let middle = (under - 0.35 * a).max(0.55 * a);
        for (k, d) in near {
            self.h[k] = self.h[k].max(middle + (a * a - d * d).sqrt());
        }
    }
}

/// Potato stick `long` metres along `x`, square with the half side `half`.
fn chip(seed: u64, long: f64, half: f64, bow: f64) -> Surf {
    let own = v(seed as f64 * 3.17, 0.0, 0.0);
    Surf::grid(40, 70, true, |u, w| {
        let a = -2.0 * PI * u;
        let (s, c) = a.sin_cos();
        let q = (s.abs().powf(4.5) + c.abs().powf(4.5)).powf(-1.0 / 4.5);
        let t = 2.0 * w - 1.0;
        // The ends are cut flat, with round edges.
        let e = ((t.abs() - 0.93) / 0.07).max(0.0);
        let end = (1.0 - e.powi(4)).max(0.0).powf(0.45);
        let x = 0.5 * long * t.signum() * (t.abs().min(0.93 + 0.07 * e.powf(0.5)));
        let p = v(x / half, 1.5 * c, 1.5 * s) + own;
        // The crust blistered and the inside shrank between the edges.
        let skin = 1.0 + 0.16 * noise(seed, p * 0.35, 2) + 0.075 * noise(seed + 1, p * 1.4, 3)
            - 0.10 * (1.0 - (2.0 * a).sin().abs());
        let r = half * q * skin * end;
        let wave = |k: u64| 0.0011 * noise(seed + k, v(1.3 * t, 0.0, 0.0) + own, 2);
        v(
            x,
            r * s + bow * (1.0 - t * t) + wave(5),
            r * c * (1.0 + 0.10 * t) + wave(6),
        )
    })
}

/// Pile of sticks: each comes to rest on the two highest places under it, one on either side of its middle.
struct Pile {
    n: usize,
    wide: f64,
    top: Vec<f64>,
}

impl Pile {
    fn at(&self, x: f64, z: f64) -> Option<usize> {
        let f = |p: f64| ((p / self.wide + 0.5) * self.n as f64) as isize;
        let (i, j) = (f(x), f(z));
        let n = self.n as isize;
        (i >= 0 && j >= 0 && i < n && j < n).then_some((j * n + i) as usize)
    }

    /// Heights of the axis at the middle, and its slope, for a stick that is let down.
    fn rest(&self, (x, z): (f64, f64), turn: f64, long: f64, half: f64) -> (f64, f64) {
        let (s, c) = turn.sin_cos();
        let m = 60;
        let half_long = 0.5 * long;
        let spot = |i: i32, k: i32| {
            let t = half_long * f64::from(i) / f64::from(m);
            let w = half * f64::from(k) / 4.0;
            (t, x + t * c - w * s, z + t * s + w * c)
        };
        let line: Vec<(f64, f64)> = (-m..=m)
            .map(|i| {
                let y = (-4..=4)
                    .filter_map(|k| {
                        let (_, p, q) = spot(i, k);
                        self.at(p, q).map(|c| self.top[c])
                    })
                    .fold(0.0, f64::max);
                (spot(i, 0).0, y)
            })
            .collect();
        // Edge of the convex hull above the middle.
        let mut best = (f64::MAX, 0.0);
        for a in line.iter().filter(|p| p.0 <= 0.0) {
            // Smallest slope that clears all on the right when the stick lies on `a`.
            let k = line
                .iter()
                .filter(|p| p.0 > a.0)
                .map(|p| (p.1 - a.1) / (p.0 - a.0))
                .fold(f64::MIN, f64::max);
            let y = a.1 - k * a.0;
            let clears = line.iter().all(|p| y + k * p.0 >= p.1 - 1e-9);
            if clears && y < best.0 {
                best = (y, k);
            }
        }
        (best.0 + half, best.1)
    }

    /// Adds a stick whose axis is at the height `y` in the middle and rises by `k`.
    fn add(&mut self, (x, z): (f64, f64), turn: f64, (long, half): (f64, f64), (y, k): (f64, f64)) {
        let (s, c) = turn.sin_cos();
        let m = 60;
        for i in -m..=m {
            for w in -5..=5 {
                let t = 0.5 * long * f64::from(i) / f64::from(m);
                let w = half * f64::from(w) / 5.0;
                if let Some(c) = self.at(x + t * c - w * s, z + t * s + w * c) {
                    self.top[c] = self.top[c].max(y + k * t + 0.9 * half);
                }
            }
        }
    }
}

/// Height of the flat of the plate, m.
const DISH: f64 = 0.006;

fn dish() -> Surf {
    let p = [
        (0.0, 0.0025),
        (0.066, 0.0025),
        (0.067, 0.0),
        (0.071, 0.0),
        (0.073, 0.003),
        (0.095, 0.0085),
        (0.1255, 0.0165),
        (0.1275, 0.0180),
        (0.1265, 0.0195),
        (0.1240, 0.0193),
        (0.096, 0.0122),
        (0.086, 0.0085),
        (0.079, 0.0066),
        (0.070, DISH),
        (0.0, DISH),
    ];
    // Rounded by three cuts of its corners.
    let mut line = p.to_vec();
    for _ in 0..3 {
        let mut next = vec![line[0]];
        for w in line.windows(2) {
            let mix = |t: f64| {
                (
                    w[0].0 + t * (w[1].0 - w[0].0),
                    w[0].1 + t * (w[1].1 - w[0].1),
                )
            };
            next.extend([mix(0.25), mix(0.75)]);
        }
        next.push(line[line.len() - 1]);
        line = next;
    }
    Surf::lathe(&line, 220)
}

/// Ketchup squeezed from a bottle that went round towards the middle.
pub(super) fn squeezed(tau: f64, gravity: f64, grams: f64, seed: u64) -> Heap {
    let hold = tau / (DENSITY * gravity);
    let mut heap = Heap::new(200, 0.090);
    let goal = 1e-3 * grams / DENSITY;
    let a = 0.0035;
    let folds = (0.0022 / heap.cell) as usize;
    // The bottle goes round outwards from the middle and back in on top of that.
    // It covers about what the paste can cover at rest: `V = (8 π / 15) √(2 c) R^(5/2)`, `c = τ / ρ g`.
    let rest = (goal * 15.0 / (8.0 * PI * (2.0 * hold).sqrt())).powf(0.4);
    let outer = (rest - 0.8 * a).clamp(0.4 * a, 0.036);
    let step = 0.0006;
    let (mut angle, mut done, mut k) = (0.6f64, 0.0, 0u32);
    let mut last = (0.0, 0.0);
    while heap.volume() < goal && k < 4000 {
        let part = heap.volume() / goal;
        let r = if part < 0.68 {
            outer * (part / 0.68).sqrt()
        } else {
            0.62 * outer * ((1.0 - part) / 0.32).max(0.0).sqrt()
        };
        let hand = 0.0018;
        let sway = |s: u64| hand * noise(seed + s, v(done / 0.02, 0.0, 0.0), 2);
        last = (r * angle.cos() + sway(0), 0.92 * r * angle.sin() + sway(1));
        let thick = 1.0 + 0.16 * noise(seed + 2, v(done / 0.009, 0.0, 0.0), 2);
        heap.lay(last.0, last.1, a * thick);
        angle += step / r.max(0.0032);
        done += step;
        k += 1;
        if k % 6 == 0 {
            heap.settle(hold, folds, 12);
        }
    }
    // The thread that tore off when the bottle was lifted leaves a point, bent over.
    let (x, z) = last;
    for i in 0..heap.h.len() {
        let (p, q) = heap.place(i);
        let d = (p - x - 0.0012).hypot(q - z);
        heap.h[i] += 0.0058 * (-(d / 0.0026).powf(1.3)).exp();
    }
    heap.settle(hold, folds, 1500);
    heap.round_off(tau, 80);
    heap.h = heap.smooth(1);
    heap
}

pub(super) fn ketchup(cx: &Cx) -> Result<Parts, String> {
    let g = cx.si("env.planet.surface_gravity")?;
    let seed = cx.count("seed") as u64;
    let tau = cx.get("yield");
    let rng = Rng::new(seed, 0x5076);
    let heap = squeezed(tau, g, cx.get("grams"), 7700 + seed);
    let at = v(0.040, DISH, 0.047);
    let n = heap.n;
    let cells = n - 1;
    let mut paste = Surf::grid(cells, cells, false, |a, b| {
        let (i, j) = (
            (a * cells as f64).round() as usize,
            ((1.0 - b) * cells as f64).round() as usize,
        );
        let k = j * n + i;
        let (x, z) = heap.place(k);
        // A film too thin to see is cut away below the face of the plate.
        v(x, heap.h[k] - 2.5e-4, z) + at
    });
    let gone: Vec<bool> = paste.v.iter().map(|p| p.y < DISH - 2.4e-4).collect();
    paste.t.retain(|t| !t.iter().all(|&i| gone[i as usize]));
    let red = Kit {
        tones: [
            [0.15, 0.004, 0.002],
            [0.25, 0.008, 0.003],
            [0.33, 0.014, 0.006],
        ]
        .iter()
        .map(|&c| rgb::reflectance(c))
        .collect(),
        tone: grain(
            0.5,
            (0.0, 1.0),
            vec![
                fractal([0.012; 3], 4, 0.25, 7710),
                fractal([0.0009; 3], 2, 0.25, 7711),
            ],
        ),
        index: 1.37,
        alpha: grain(0.055, (0.03, 0.2), vec![fractal([0.01; 3], 3, 0.02, 7712)]),
        relief: Some(grain(
            0.0,
            (-1.0, 1.0),
            vec![fractal([0.0016; 3], 2, 0.9e-5, 7713)],
        )),
        through: 0.0,
        lying: false,
    };
    let mut out = vec![
        dish().round(stuff::glaze([0.80, 0.79, 0.75], 0.03, 7720)?)?,
        paste.round(red.made()?)?,
    ];

    // Chips.
    let mut pile = Pile {
        n: 320,
        wide: 0.32,
        top: vec![0.0; 320 * 320],
    };
    for i in 0..pile.top.len() {
        let p = |k: usize| (k as f64 + 0.5) / 320.0 * 0.32 - 0.16;
        let r = p(i % 320).hypot(p(i / 320));
        pile.top[i] = if r < 0.127 {
            DISH + 0.0135 * ((r - 0.076) / 0.049).max(0.0).powf(1.2)
        } else {
            0.0
        };
    }
    let mut kinds = [Surf::default(), Surf::default(), Surf::default()];
    let count = cx.count("chips") as u32;
    let mut tops: Vec<(V, V)> = Vec::new();
    for i in 0..count {
        let u = |k| rng.uniform_f64(i, 1, k);
        let long = 0.038 + 0.058 * u(0).sqrt();
        let half = 0.0042 + 0.0010 * u(1);
        // Of some places where it could fall it slides into the lowest.
        let mut best = (f64::MAX, (0.0, 0.0), 0.0, (0.0, 0.0));
        for t in 0..26 {
            let w = |k| rng.uniform_f64(i, 20 + t, k);
            let (r, a) = (0.074 * w(0).powf(0.6), 2.0 * PI * w(1));
            let (mut x, mut z) = (-0.020 + 1.1 * r * a.cos(), -0.028 + 0.80 * r * a.sin());
            let mut turn = PI * w(2);
            if i + 1 == count {
                // The last one was dipped.
                (x, z, turn) = (0.004, 0.022, 0.62);
            }
            let (s, c) = turn.sin_cos();
            let hits = (-10..=10).any(|k| {
                let t = 0.05 * f64::from(k) * long;
                (x + t * c - at.x).hypot(z + t * s - at.z) < 0.038
            });
            if hits && i + 1 < count {
                continue;
            }
            let (y, slope) = pile.rest((x, z), turn, long, half);
            let score = y + 0.02 * slope.abs();
            if score < best.0 {
                best = (score, (x, z), turn, (y, slope));
            }
        }
        let (score, (x, z), turn, (y, slope)) = best;
        if score > 1.0 {
            continue;
        }
        pile.add((x, z), turn, (long, half), (y, slope));
        let (s, c) = turn.sin_cos();
        let along = v(c, slope, s).normalized();
        let side = v(-s, 0.0, c);
        let up = side.cross(along);
        let up = if up.y < 0.0 { up * -1.0 } else { up };
        let mut one = chip(7800 + u64::from(i) * 3, long, half, 0.0025 * (u(5) - 0.4));
        one.map(|p| along * p.x + up * p.y + side * p.z + v(x, y, z));
        tops.push((v(x, y, z) + up * half, along * (0.45 * long)));
        kinds[(u(6) * 3.0) as usize % 3].add(one);
    }
    for (k, s) in kinds.into_iter().enumerate() {
        let k32 = k as u32;
        let shift = [0.22, 0.38, 0.54][k];
        let crust = Kit {
            tones: [
                [0.84, 0.60, 0.20],
                [0.78, 0.47, 0.095],
                [0.64, 0.31, 0.045],
                [0.34, 0.12, 0.024],
            ]
            .iter()
            .map(|&c| rgb::reflectance(c))
            .collect(),
            tone: grain(
                shift,
                (0.0, 1.0),
                vec![
                    fractal([0.011; 3], 4, 0.44, 7730 + 10 * k32),
                    fractal([0.0018; 3], 3, 0.24, 7731 + 10 * k32),
                ],
            ),
            index: 1.47,
            alpha: grain(
                0.40,
                (0.14, 0.7),
                vec![fractal([0.006; 3], 4, 0.16, 7732 + k32)],
            ),
            relief: Some(grain(
                0.0,
                (-1.0, 1.0),
                vec![
                    fractal([0.0024; 3], 4, 1.8e-4, 7735 + 10 * k32),
                    fractal([0.0007; 3], 2, 5.0e-5, 7736 + 10 * k32),
                ],
            )),
            through: 0.0,
            lying: false,
        };
        out.push(s.round(crust.made()?)?);
    }
    // Salt, on the chips and beside them.
    let mut salt = Surf::default();
    for i in 0..520u32 {
        let u = |k| rng.uniform_f64(i, 9, k);
        let half = 1.0e-4 + 1.6e-4 * u(0);
        let to = if i % 3 > 0 && !tops.is_empty() {
            let (c, l) = tops[(u(1) * tops.len() as f64) as usize % tops.len()];
            let side = v(-l.z, 0.0, l.x).normalized();
            c + l * (2.0 * u(2) - 1.0) + side * (0.0034 * (2.0 * u(3) - 1.0)) - v(0.0, 5e-5, 0.0)
        } else {
            let (r, a) = (0.070 * u(1).sqrt(), 2.0 * PI * u(2));
            v(r * a.cos(), DISH + half, r * a.sin())
        };
        let (s, c) = (6.0 * u(4)).sin_cos();
        let mut grain = Surf::block(v(-half, -half, -half), v(half, half, half), 0.2 * half);
        grain.map(|p| v(p.x * c + p.z * s, p.y, p.z * c - p.x * s) + to);
        salt.add(grain);
    }
    out.push(salt.with(stuff::glaze([0.86, 0.86, 0.86], 0.15, 7760)?)?);
    Ok(out.into())
}
