//! Rising and drifting gas: the flow of `echo-fluid` with a carried scalar.
//!
//! The scalar is the share of source gas (smoke, fuel, vapour). Its lift drives the flow.
//!
//! Terms: PH-05-029, PH-05-054, PH-05-032

use echo_core::units::Length;
use echo_fluid::incompressible::{Grid, KinematicViscosity, PeriodicFlow};
use echo_light::volume::heterogeneous::Lattice;
use rayon::prelude::*;

use crate::shapes::{V, v};

/// Box, resolution and length of a run.
pub(crate) struct Rise {
    /// Width of the box along x and z, m.
    pub(crate) width: f64,
    /// Height, m.
    pub(crate) height: f64,
    /// Cells across the width, made of the factors 2, 3 and 5.
    pub(crate) cells: usize,
    /// Effective viscosity and diffusivity of the unresolved motion, m²/s.
    pub(crate) mixing: f64,
    /// Wind along x and z, m/s.
    pub(crate) wind: [f64; 2],
    /// Length of the run, s.
    pub(crate) duration: f64,
    /// Largest number of steps.
    pub(crate) steps: usize,
}

fn text(e: impl std::fmt::Debug) -> String {
    format!("{e:?}")
}

/// Runs from `initial`. `source(x, t, dt, s)` is the scalar after the supply of one step, and
/// `lift` the upward acceleration for a value of the scalar. The box is periodic sideways; gas
/// that reaches the top is taken away.
pub(crate) fn rise(
    r: &Rise,
    lift: impl Fn(f64) -> f64 + Sync,
    source: impl Fn(V, f64, f64, f64) -> f64 + Sync,
    initial: impl Fn(V) -> f64,
) -> Result<Lattice, String> {
    let h = r.width / r.cells as f64;
    // Lengths that the direct pressure solver can split.
    let smooth = |mut n: usize| {
        [2, 3, 5].iter().for_each(|&p| {
            while n % p == 0 {
                n /= p;
            }
        });
        n == 1
    };
    let mut ny = (r.height / h).ceil() as usize;
    while !smooth(ny) {
        ny += 1;
    }
    let n = [r.cells, ny, r.cells];
    let grid = Grid::new(n, [Length::new(h); 3], [true; 3]).map_err(text)?;
    let nu = KinematicViscosity::new(r.mixing);
    let mut flow = PeriodicFlow::new(&grid, nu, nu, 1).map_err(text)?;
    flow.velocity[0].fill(r.wind[0]);
    flow.velocity[2].fill(r.wind[1]);
    let corner = v(0.5 * (h - r.width), 0.5 * h, 0.5 * (h - r.width));
    let row = |i: usize| i / n[0] % ny;
    let place =
        |i: usize| corner + v((i % n[0]) as f64, row(i) as f64, (i / (n[0] * ny)) as f64) * h;
    flow.scalars[0] = (0..grid.cell_count()).map(|i| initial(place(i))).collect();
    let mut t = 0.0;
    for _ in 0..r.steps {
        if t >= r.duration {
            break;
        }
        let fastest = flow
            .velocity
            .par_iter()
            .flatten()
            .map(|u| u.abs())
            .reduce(|| 0.0, f64::max);
        let pull = flow.scalars[0]
            .par_iter()
            .map(|&s| lift(s).abs())
            .reduce(|| 0.0, f64::max);
        let dt = (0.45 * h / fastest.max(1e-9))
            .min((0.5 * h / pull.max(1e-9)).sqrt())
            .min(0.15 * h * h / r.mixing.max(1e-12))
            .min(r.duration - t);
        flow.scalars[0]
            .par_iter_mut()
            .enumerate()
            .for_each(|(i, s)| {
                *s = if row(i) + 3 > ny {
                    0.0
                } else {
                    source(place(i), t, dt, s.clamp(0.0, 1.0))
                };
            });
        // The height is periodic too: a braking layer at its ends stands for the ground and for
        // the open sky.
        let (s, u) = (&flow.scalars[0], &flow.velocity);
        let force: [Vec<f64>; 3] = std::array::from_fn(|c| {
            let still = [r.wind[0], 0.0, r.wind[1]][c];
            (0..s.len())
                .into_par_iter()
                .map(|i| {
                    let y = row(i);
                    let brake = if y == 0 {
                        0.5 / dt
                    } else if y + 3 > ny {
                        0.1 / dt
                    } else {
                        0.0
                    };
                    let mut a = -brake * (u[c][i] - still);
                    if c == 1 && y > 0 {
                        // Faces lie between two cells.
                        a += lift(0.5 * (s[i] + s[i - n[0]]));
                    }
                    a
                })
                .collect()
        });
        flow.step(dt, &force);
        t += dt;
    }
    if t < r.duration * (1.0 - 1e-9) {
        return Err(format!(
            "流れの計算が {} 歩で {t:.2} s までしか進みません",
            r.steps
        ));
    }
    let values = flow.scalars[0].iter().map(|s| s.clamp(0.0, 1.0)).collect();
    Lattice::new(corner, Length::new(h), n, values).map_err(text)
}

/// The same lattice with `f` of each value.
pub(crate) fn mapped(l: &Lattice, f: impl Fn(V, f64) -> f64 + Sync) -> Result<Lattice, String> {
    let b = l.bounds();
    let h = l.spacing();
    let dims = [b.max.x - b.min.x, b.max.y - b.min.y, b.max.z - b.min.z]
        .map(|s| (s / h).round() as usize + 1);
    let nodes: Vec<(V, f64)> = l.nodes().collect();
    let values = nodes.par_iter().map(|&(p, s)| f(p, s)).collect();
    Lattice::new(b.min, Length::new(h), dims, values).map_err(text)
}
