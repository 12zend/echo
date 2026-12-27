//! Flow of a gas with an axis of symmetry (Euler equations), for shock waves around bodies and in jets.
//!
//! Finite volumes with the HLLC flux of Toro, limited slopes and Heun's two steps. A body is laid over the grid:
//! cells inside it mirror the state outside its surface, so that no gas goes through. Friction is left out.
//!
//! Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016

use rayon::prelude::*;

/// Density, velocity along and away from the axis, and pressure.
pub(super) type State = [f64; 4];

/// What lies beyond the outer edges.
#[derive(Clone, Copy)]
pub(super) enum Edge {
    /// The flow goes on as it is.
    Open,
    /// This state.
    Fixed(State),
}

/// Cells of the size `h`: `nx` along the axis from `x0`, `nr` away from it.
#[derive(Clone)]
pub(super) struct Gas {
    pub(super) nx: usize,
    pub(super) nr: usize,
    pub(super) h: f64,
    pub(super) x0: f64,
    pub(super) gamma: f64,
    pub(super) q: Vec<State>,
}

/// Cell of the body and the weights of the cells around its mirror point.
struct Ghost {
    cell: usize,
    from: [(usize, f64); 4],
    normal: [f64; 2],
}

fn minmod(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else if a.abs() < b.abs() {
        a
    } else {
        b
    }
}

/// Slope of van Leer's monotonized differences.
fn slope(a: f64, b: f64) -> f64 {
    minmod(0.5 * (a + b), 2.0 * minmod(a, b))
}

/// HLLC flux through a face; `n` is the component of the velocity across it (1 or 2).
fn flux(l: State, r: State, n: usize, gamma: f64) -> State {
    let t = 3 - n;
    let sound = |q: &State| (gamma * q[3] / q[0]).sqrt();
    let energy = |q: &State| q[3] / (gamma - 1.0) + 0.5 * q[0] * (q[1] * q[1] + q[2] * q[2]);
    let (cl, cr) = (sound(&l), sound(&r));
    let (sl, sr) = ((l[n] - cl).min(r[n] - cr), (l[n] + cl).max(r[n] + cr));
    let plain = |q: &State| {
        let m = q[0] * q[n];
        let mut f = [m, 0.0, 0.0, (energy(q) + q[3]) * q[n]];
        f[n] = m * q[n] + q[3];
        f[t] = m * q[t];
        f
    };
    if sl >= 0.0 {
        return plain(&l);
    }
    if sr <= 0.0 {
        return plain(&r);
    }
    let (ml, mr) = (l[0] * (sl - l[n]), r[0] * (sr - r[n]));
    let star = (r[3] - l[3] + ml * l[n] - mr * r[n]) / (ml - mr);
    let (q, s, m) = if star >= 0.0 {
        (&l, sl, ml)
    } else {
        (&r, sr, mr)
    };
    let f = plain(q);
    let e = energy(q);
    let d = m / (s - star);
    let mut u = [q[0], 0.0, 0.0, e];
    u[1] = q[0] * q[1];
    u[2] = q[0] * q[2];
    let mut w = [d, 0.0, 0.0, 0.0];
    w[n] = d * star;
    w[t] = d * q[t];
    w[3] = d * (e / q[0] + (star - q[n]) * (star + q[3] / m));
    std::array::from_fn(|k| f[k] + s * (w[k] - u[k]))
}

impl Gas {
    pub(super) fn new(
        (nx, nr): (usize, usize),
        h: f64,
        x0: f64,
        gamma: f64,
        start: impl Fn(f64, f64) -> State,
    ) -> Self {
        let q = (0..nx * nr)
            .map(|i| {
                start(
                    x0 + ((i % nx) as f64 + 0.5) * h,
                    ((i / nx) as f64 + 0.5) * h,
                )
            })
            .collect();
        Self {
            nx,
            nr,
            h,
            x0,
            gamma,
            q,
        }
    }

    /// The same flow on cells of half the size.
    pub(super) fn finer(&self) -> Self {
        Self::new(
            (2 * self.nx, 2 * self.nr),
            0.5 * self.h,
            self.x0,
            self.gamma,
            |x, r| self.at(x, r),
        )
    }

    fn around(&self, x: f64, r: f64) -> [(usize, f64); 4] {
        let u = ((x - self.x0) / self.h - 0.5).clamp(0.0, self.nx as f64 - 1.001);
        let w = (r / self.h - 0.5).clamp(0.0, self.nr as f64 - 1.001);
        let (i, j, a, b) = (u as usize, w as usize, u.fract(), w.fract());
        let c = j * self.nx + i;
        [
            (c, (1.0 - a) * (1.0 - b)),
            (c + 1, a * (1.0 - b)),
            (c + self.nx, (1.0 - a) * b),
            (c + self.nx + 1, a * b),
        ]
    }

    /// State between the middles of the cells.
    pub(super) fn at(&self, x: f64, r: f64) -> State {
        let mut s = [0.0; 4];
        for (c, w) in self.around(x, r) {
            (0..4).for_each(|k| s[k] += w * self.q[c][k]);
        }
        s
    }

    /// Cells inside the body `inside(x, r) < 0` (distance to its surface, m).
    fn ghosts(&self, distance: &(impl Fn(f64, f64) -> f64 + Sync)) -> Vec<Ghost> {
        let (h, nx) = (self.h, self.nx);
        (0..self.q.len())
            .into_par_iter()
            .filter_map(|cell| {
                let x = self.x0 + ((cell % nx) as f64 + 0.5) * h;
                let r = ((cell / nx) as f64 + 0.5) * h;
                let d = distance(x, r);
                if d >= 0.0 {
                    return None;
                }
                let e = 0.25 * h;
                let g = [
                    distance(x + e, r) - distance(x - e, r),
                    distance(x, r + e) - distance(x, r - e),
                ];
                let size = g[0].hypot(g[1]).max(1e-30);
                let normal = [g[0] / size, g[1] / size];
                let far = 2.0 * d.abs().min(3.0 * h) + 0.0;
                Some(Ghost {
                    cell,
                    from: self.around(x + normal[0] * far, (r + normal[1] * far).abs()),
                    normal,
                })
            })
            .collect()
    }

    fn fill(&mut self, ghosts: &[Ghost]) {
        let new: Vec<State> = ghosts
            .par_iter()
            .map(|g| {
                let mut s = [0.0; 4];
                for (c, w) in g.from {
                    (0..4).for_each(|k| s[k] += w * self.q[c][k]);
                }
                let across = s[1] * g.normal[0] + s[2] * g.normal[1];
                s[1] -= 2.0 * across * g.normal[0];
                s[2] -= 2.0 * across * g.normal[1];
                s
            })
            .collect();
        for (g, s) in ghosts.iter().zip(new) {
            self.q[g.cell] = s;
        }
    }

    /// Rates of change of the conserved quantities.
    fn rates(&self, left: &(impl Fn(f64) -> State + Sync), top: Edge, right: Edge) -> Vec<State> {
        let (nx, nr, h) = (self.nx, self.nr, self.h);
        // Two more cells on every side.
        let wide = nx + 4;
        let mut q = vec![[0.0; 4]; wide * (nr + 4)];
        q.par_chunks_mut(wide).enumerate().for_each(|(j, row)| {
            let from = match j {
                0 | 1 => 1 - j,
                _ => (j - 2).min(nr - 1),
            };
            row[2..nx + 2].copy_from_slice(&self.q[from * nx..(from + 1) * nx]);
            if j < 2 {
                // Mirror at the axis.
                row.iter_mut().for_each(|q| q[2] = -q[2]);
            }
            if let (true, Edge::Fixed(s)) = (j >= nr + 2, top) {
                row.fill(s);
            }
            let first = left((from as f64 + 0.5) * h);
            let last = match right {
                Edge::Fixed(s) => s,
                Edge::Open => row[nx + 1],
            };
            row[..2].fill(first);
            row[nx + 2..].fill(last);
        });
        // Flux between the cells `b` and `b + step`.
        let face = |b: usize, step: usize, n: usize| {
            let (a, b, c, d) = (&q[b - step], &q[b], &q[b + step], &q[b + 2 * step]);
            let l: State = std::array::from_fn(|k| b[k] + 0.5 * slope(b[k] - a[k], c[k] - b[k]));
            let r: State = std::array::from_fn(|k| c[k] - 0.5 * slope(c[k] - b[k], d[k] - c[k]));
            flux(l, r, n, self.gamma)
        };
        let mut away = vec![[0.0; 4]; nx * (nr + 1)];
        away.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            for (i, f) in row.iter_mut().enumerate() {
                *f = face((j + 1) * wide + i + 2, wide, 2);
            }
        });
        let mut out = vec![[0.0; 4]; nx * nr];
        out.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            let r = (j as f64 + 0.5) * h;
            let mut before = face((j + 2) * wide + 1, 1, 1);
            for (i, out) in row.iter_mut().enumerate() {
                let c = (j + 2) * wide + i + 2;
                let after = face(c, 1, 1);
                let (low, high) = (&away[j * nx + i], &away[(j + 1) * nx + i]);
                let q = &q[c];
                let e = q[3] / (self.gamma - 1.0) + 0.5 * q[0] * (q[1] * q[1] + q[2] * q[2]);
                let m = q[0] * q[2] / r;
                let side = [m, m * q[1], m * q[2], (e + q[3]) * q[2] / r];
                *out = std::array::from_fn(|k| {
                    (before[k] - after[k] + low[k] - high[k]) / h - side[k]
                });
                before = after;
            }
        });
        out
    }

    /// Runs `steps` steps around the body with the distance `distance(x, r)` to its surface (negative inside).
    pub(super) fn run(
        &mut self,
        steps: usize,
        distance: impl Fn(f64, f64) -> f64 + Sync,
        left: impl Fn(f64) -> State + Sync,
        (top, right): (Edge, Edge),
    ) -> Result<(), String> {
        let ghosts = self.ghosts(&distance);
        let g = self.gamma;
        let up = |q: &State| {
            [
                q[0],
                q[0] * q[1],
                q[0] * q[2],
                q[3] / (g - 1.0) + 0.5 * q[0] * (q[1] * q[1] + q[2] * q[2]),
            ]
        };
        let down = |u: State| {
            let d = u[0].max(1e-4);
            let (a, b) = (u[1] / d, u[2] / d);
            let p = (g - 1.0) * (u[3] - 0.5 * d * (a * a + b * b));
            [d, a, b, p.max(1e-4)]
        };
        self.fill(&ghosts);
        for _ in 0..steps {
            let fastest = self
                .q
                .par_iter()
                .map(|q| q[1].abs() + q[2].abs() + 2.0 * (g * q[3] / q[0]).sqrt())
                .reduce(|| 0.0, f64::max);
            if !fastest.is_finite() {
                return Err("気体の流れの計算が発散した".into());
            }
            let dt = 0.7 * self.h / fastest;
            let old: Vec<State> = self.q.iter().map(up).collect();
            for half in [false, true] {
                let rate = self.rates(&left, top, right);
                self.q.par_iter_mut().enumerate().for_each(|(i, q)| {
                    let u = up(q);
                    *q = down(std::array::from_fn(|k| {
                        let new = u[k] + dt * rate[i][k];
                        if half { 0.5 * (old[i][k] + new) } else { new }
                    }));
                });
                self.fill(&ghosts);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Taylor and Maccoll's flow about a cone behind a shock of the angle `beta`: the half angle of the cone and
    /// the pressure on it against that of the stream.
    fn cone_behind(mach: f64, beta: f64, g: f64) -> (f64, f64) {
        let m = (mach * beta.sin()).powi(2);
        let jump = 1.0 + 2.0 * g / (g + 1.0) * (m - 1.0);
        let turn =
            (2.0 / beta.tan() * (m - 1.0) / (mach * mach * (g + (2.0 * beta).cos()) + 2.0)).atan();
        let after = (((1.0 + 0.5 * (g - 1.0) * m) / (g * m - 0.5 * (g - 1.0))).sqrt())
            / (beta - turn).sin();
        // Speed against that of an expansion into the vacuum.
        let speed = (1.0 + 2.0 / ((g - 1.0) * after * after)).sqrt().recip();
        let mut y = [speed * (beta - turn).cos(), -speed * (beta - turn).sin()];
        let slope = |t: f64, y: [f64; 2]| {
            let a = 0.5 * (g - 1.0) * (1.0 - y[0] * y[0] - y[1] * y[1]);
            [
                y[1],
                (y[1] * y[1] * y[0] - a * (2.0 * y[0] + y[1] / t.tan())) / (a - y[1] * y[1]),
            ]
        };
        let (mut t, d) = (beta, 1e-5);
        while y[1] < 0.0 && t > 1e-3 {
            let k = slope(t, y);
            let k = slope(t - 0.5 * d, [y[0] - 0.5 * d * k[0], y[1] - 0.5 * d * k[1]]);
            y = [y[0] - d * k[0], y[1] - d * k[1]];
            t -= d;
        }
        let rest = |v2: f64| (1.0 - v2).powf(g / (g - 1.0));
        (
            t,
            jump * rest(y[0] * y[0] + y[1] * y[1]) / rest(speed * speed),
        )
    }

    /// Cone of the half angle 10° at Mach 2 against the exact similar solution.
    #[test]
    fn a_cone_makes_the_known_shock() {
        let gamma = 1.4;
        let half = 10f64.to_radians();
        let (mut a, mut b) = (30.1f64.to_radians(), 40f64.to_radians());
        for _ in 0..40 {
            let m = 0.5 * (a + b);
            if cone_behind(2.0, m, gamma).0 < half {
                a = m
            } else {
                b = m
            }
        }
        let (want, press) = (a.to_degrees(), cone_behind(2.0, a, gamma).1);
        let stream = [1.0, 2.0 * f64::sqrt(gamma), 0.0, 1.0];
        let mut gas = Gas::new((200, 130), 0.01, -0.2, gamma, |_, _| stream);
        let cone = |x: f64, r: f64| r * half.cos() - x * half.sin();
        gas.run(700, cone, |_| stream, (Edge::Open, Edge::Open))
            .unwrap();
        // Middle of the weak jump, far from the tip: the steepest rise.
        let x = 1.6;
        let rise = |r: f64| gas.at(x, r - 0.01)[3] - gas.at(x, r + 0.01)[3];
        let r = (500..1250)
            .map(|i| 1e-3 * f64::from(i))
            .max_by(|&a, &b| rise(a).total_cmp(&rise(b)))
            .unwrap();
        let angle = (r / x).atan().to_degrees();
        assert!((angle - want).abs() < 1.0, "{angle} {want}");
        let wall = gas.at(x, x * half.tan() + 0.012)[3];
        assert!((wall / press - 1.0).abs() < 0.03, "{wall} {press}");
    }
}
