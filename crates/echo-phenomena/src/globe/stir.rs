//! Flat flows that carry a pattern along: the way of the air or the water is followed back to where it came
//! from, so that fine threads stay sharp however coarse the grid of the flow is.
//!
//! Terms: PH-05-010, PH-10-001

use std::f64::consts::PI;

use echo_core::rng::Rng;
use echo_core::units::Length;
use echo_fluid::incompressible::{Grid, KinematicViscosity, PeriodicFlow};
use rayon::prelude::*;

use super::text;

/// Velocities of a flow at even times on a periodic grid. Lengths and times are in the units of the flow.
pub(super) struct Drift {
    n: [usize; 2],
    h: f64,
    /// Time between two pictures.
    every: f64,
    frames: Vec<[Vec<f32>; 2]>,
}

impl Drift {
    fn keep(&mut self, flow: &PeriodicFlow) {
        self.frames
            .push([0, 2].map(|c| flow.velocity[c].iter().map(|x| *x as f32).collect()));
    }

    /// Velocity at the place `(x, z)` and the time `t`.
    pub(super) fn at(&self, x: f64, z: f64, t: f64) -> [f64; 2] {
        let last = self.frames.len() - 1;
        let q = (t / self.every).clamp(0.0, last as f64);
        let k = (q as usize).min(last.saturating_sub(1));
        let f = q - k as f64;
        std::array::from_fn(|c| {
            // Velocities lie on the lower faces of the cells.
            let shift = [[0.0, 0.5], [0.5, 0.0]][c];
            let (a, b) = (x / self.h - shift[0], z / self.h - shift[1]);
            let (i, j) = (a.floor(), b.floor());
            let (p, q) = (a - i, b - j);
            let cell = |i: f64, n: usize| (i as i64).rem_euclid(n as i64) as usize;
            let (i0, i1) = (cell(i, self.n[0]), cell(i + 1.0, self.n[0]));
            let (j0, j1) = (cell(j, self.n[1]), cell(j + 1.0, self.n[1]));
            let one = |g: &[f32]| {
                let v = |i: usize, j: usize| f64::from(g[j * self.n[0] + i]);
                (v(i0, j0) * (1.0 - p) + v(i1, j0) * p) * (1.0 - q)
                    + (v(i0, j1) * (1.0 - p) + v(i1, j1) * p) * q
            };
            let now = one(&self.frames[k][c]);
            if last == 0 {
                now
            } else {
                now * (1.0 - f) + one(&self.frames[k + 1][c]) * f
            }
        })
    }

    /// Follows what is at `(x, z)` at the time `t` back for `long`, in steps of `dt` (midpoint rule). `see`
    /// is told each place with the time that has gone by; it stops the walk with `false`.
    pub(super) fn back(
        &self,
        (mut x, mut z): (f64, f64),
        t: f64,
        (long, dt): (f64, f64),
        mut see: impl FnMut(f64, f64, f64) -> bool,
    ) -> (f64, f64) {
        let n = (long / dt).ceil() as usize;
        for i in 0..n {
            let now = t - i as f64 * dt;
            let [u, w] = self.at(x, z, now);
            let [u, w] = self.at(x - 0.5 * dt * u, z - 0.5 * dt * w, now - 0.5 * dt);
            x -= dt * u;
            z -= dt * w;
            if !see(x, z, (i + 1) as f64 * dt) {
                break;
            }
        }
        (x, z)
    }
}

/// Wake of a round obstacle of the diameter 1 in a stream of the speed 1 at the Reynolds number `reynolds`,
/// in a box of `size` diameters with the obstacle at `(4, half the width)`. The flow runs for `warm` and is
/// then kept for `long`. `fine` cells go along the diameter.
///
/// Terms: PH-05-010, PH-05-011
pub(super) fn wake(
    reynolds: f64,
    size: [usize; 2],
    fine: usize,
    (warm, long): (f64, f64),
) -> Result<Drift, String> {
    let [nx, nz] = size.map(|s| s * fine);
    let h = 1.0 / fine as f64;
    let grid = Grid::new([nx, 1, nz], [Length::new(h); 3], [true; 3]).map_err(text)?;
    let nu = KinematicViscosity::new(1.0 / reynolds);
    let mut flow = PeriodicFlow::new(&grid, nu, nu, 0).map_err(text)?;
    flow.velocity[0].fill(1.0);
    let middle = 0.5 * size[1] as f64;
    let inside = |i: usize| {
        let (x, z) = (
            ((i % nx) as f64 + 0.5) * h - 4.0,
            ((i / nx) as f64 + 0.5) * h - middle,
        );
        0.5 - x.hypot(z)
    };
    let solid: Vec<f64> = (0..nx * nz)
        .map(|i| (inside(i) / h + 0.5).clamp(0.0, 1.0))
        .collect();
    // The ends of the box let the stream in anew.
    let fresh: Vec<f64> = (0..nx * nz)
        .map(|i| (((i % nx) as f64 / nx as f64 - 0.93) / 0.03).clamp(0.0, 1.0))
        .collect();
    let dt = 0.4 * h / 1.7;
    let every = 0.25;
    let stride = (every / dt).ceil() as usize;
    let dt = every / stride as f64;
    let mut out = Drift {
        n: [nx, nz],
        h,
        every,
        frames: Vec::new(),
    };
    let steps = ((warm + long) / dt).ceil() as usize;
    for step in 0..=steps {
        if step as f64 * dt >= warm - 1e-9 && step % stride == 0 {
            out.keep(&flow);
        }
        let u = &flow.velocity;
        // A short push to one side at the start lets the wake choose a side.
        let push = if (step as f64) * dt < 4.0 { 0.3 } else { 0.0 };
        let force: [Vec<f64>; 3] = std::array::from_fn(|c| {
            let still = if c == 0 { 1.0 } else { 0.0 };
            (0..nx * nz)
                .map(|i| {
                    let brake = 0.7 * solid[i] * u[c][i] + 0.4 * fresh[i] * (u[c][i] - still);
                    let near = c == 2 && inside(i) > -1.0;
                    f64::from(u8::from(near)) * push - brake / dt
                })
                .collect()
        });
        flow.step(dt, &force);
    }
    Ok(out)
}

/// Eddies in a square of the side `side` that repeats, `n` cells wide, with the root mean square speed 1 at
/// the start. They start as random waves of about the length `size`, merge and draw threads between them
/// for the time `long` (in units of the length over the speed).
///
/// Terms: PH-10-001
pub(super) fn eddies(
    seed: u64,
    n: usize,
    (side, size): (f64, f64),
    long: f64,
    frames: usize,
) -> Result<Drift, String> {
    let h = side / n as f64;
    let grid = Grid::new([n, 1, n], [Length::new(h); 3], [true; 3]).map_err(text)?;
    let nu = KinematicViscosity::new(0.015 * h);
    let mut flow = PeriodicFlow::new(&grid, nu, nu, 0).map_err(text)?;
    let rng = Rng::new(seed, 0xEDD1);
    // Waves that fit into the square, in a ring around the wanted length.
    let k0 = side / size;
    let mut waves = Vec::new();
    let most = (1.6 * k0).ceil() as i32;
    for i in -most..=most {
        for j in 0..=most {
            let k = f64::from(i).hypot(f64::from(j));
            if (0.5 * k0..1.6 * k0).contains(&k) && (j > 0 || i > 0) {
                let id = ((i + most) * 512 + j) as u32;
                let g = (-2.0 * (1.0 - rng.uniform_f64(id, 0, 0)).ln()).sqrt();
                let s = (-((k / k0 - 1.0) / 0.35).powi(2)).exp() * g / k;
                waves.push((
                    f64::from(i),
                    f64::from(j),
                    s,
                    2.0 * PI * rng.uniform_f64(id, 0, 1),
                ));
            }
        }
    }
    // Stream function at the corners, so that the flow has no sources on the grid.
    let psi: Vec<f64> = (0..n * n)
        .into_par_iter()
        .map(|c| {
            let (x, z) = ((c % n) as f64 / n as f64, (c / n) as f64 / n as f64);
            waves
                .iter()
                .map(|(i, j, s, p)| s * (2.0 * PI * (i * x + j * z) + p).cos())
                .sum()
        })
        .collect();
    for c in 0..n * n {
        let (i, j) = (c % n, c / n);
        flow.velocity[0][c] = (psi[(j + 1) % n * n + i] - psi[c]) / h;
        flow.velocity[2][c] = -(psi[j * n + (i + 1) % n] - psi[c]) / h;
    }
    let mean = (0..n * n)
        .map(|c| flow.velocity[0][c].powi(2) + flow.velocity[2][c].powi(2))
        .sum::<f64>()
        / (n * n) as f64;
    for c in [0, 2] {
        flow.velocity[c]
            .iter_mut()
            .for_each(|u| *u /= mean.sqrt().max(1e-12));
    }
    let every = long / frames as f64;
    let stride = (every / (0.3 * h / 2.5)).ceil().max(1.0) as usize;
    let mut out = Drift {
        n: [n, n],
        h,
        every,
        frames: Vec::new(),
    };
    let still = [vec![0.0; n * n], vec![0.0; n * n], vec![0.0; n * n]];
    out.keep(&flow);
    for _ in 0..frames {
        for _ in 0..stride {
            flow.step(every / stride as f64, &still);
        }
        out.keep(&flow);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A wake at a Reynolds number of 100 sheds a pair of eddies with the Strouhal number 0.165 (Williamson
    /// 1996); the narrow box and the coarse grid raise it a little.
    #[test]
    fn wake_beats_at_the_strouhal_number() {
        let w = wake(100.0, [20, 9], 10, (40.0, 40.0)).unwrap();
        // Sideways speed behind the obstacle.
        let s: Vec<f64> = (0..=800)
            .map(|i| w.at(7.0, 4.5, 0.05 * f64::from(i))[1])
            .collect();
        let up: Vec<usize> = (1..s.len())
            .filter(|&i| s[i - 1] <= 0.0 && s[i] > 0.0)
            .collect();
        let beats = (up.len() - 1) as f64;
        let time = 0.05 * (up[up.len() - 1] - up[0]) as f64;
        let strouhal = beats / time;
        assert!((0.15..0.21).contains(&strouhal), "{strouhal}");
    }

    /// What flows into a cell flows out of it.
    #[test]
    fn eddies_neither_gain_nor_lose_water() {
        let d = eddies(3, 48, (6.0, 1.5), 1.0, 8).unwrap();
        assert!((8.0 * d.every - 1.0).abs() < 1e-12);
        // Divergence on the grid, against the size of its terms.
        let (n, f) = (48, &d.frames[8]);
        let (mut div, mut size) = (0.0, 0.0);
        for j in 0..n {
            for i in 0..n {
                let c = j * n + i;
                let a = f64::from(f[0][j * n + (i + 1) % n] - f[0][c]);
                let b = f64::from(f[1][(j + 1) % n * n + i] - f[1][c]);
                div += (a + b).powi(2);
                size += a * a + b * b;
            }
        }
        assert!(div < 1e-6 * size, "{div} {size}");
    }
}
