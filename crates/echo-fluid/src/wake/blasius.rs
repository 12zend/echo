//! Blasius similarity solution of the laminar boundary layer on a flat plate at zero pressure
//! gradient.
//!
//! With η = y √(U / (ν x)) and u = U f'(η), the boundary-layer equations reduce to
//! `f''' + ½ f f'' = 0` with `f(0) = f'(0) = 0` and `f'(∞) = 1` (Blasius 1908; Schlichting,
//! *Boundary-Layer Theory*, edition to be confirmed). The dimensionless wall shear is
//! `f''(0) = C_f √Re_x / 2`, and the tabulated value is 0.332 (0.33206 to five digits).
//!
//! The ODE is integrated by classical RK4. The wall curvature `f''(0)` is found by bisection
//! on the far-field residual `f'(η_max) − 1`.
//!
//! Terms: PH-05-008

/// Solution of the Blasius equation on `[0, η_max]` with a uniform sample grid.
#[derive(Debug, Clone, PartialEq)]
pub struct BlasiusProfile {
    /// Similarity coordinate η at each sample.
    pub eta: Vec<f64>,
    /// Stream function f(η).
    pub f: Vec<f64>,
    /// Velocity ratio u/U = f'(η).
    pub fp: Vec<f64>,
    /// f''(η).
    pub fpp: Vec<f64>,
}

fn rhs(y: [f64; 3]) -> [f64; 3] {
    [y[1], y[2], -0.5 * y[0] * y[2]]
}

fn axpy(a: [f64; 3], b: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]]
}

fn rk4(y: [f64; 3], h: f64) -> [f64; 3] {
    let k1 = rhs(y);
    let k2 = rhs(axpy(y, k1, 0.5 * h));
    let k3 = rhs(axpy(y, k2, 0.5 * h));
    let k4 = rhs(axpy(y, k3, h));
    let mut out = [0.0; 3];
    for (i, o) in out.iter_mut().enumerate() {
        *o = y[i] + h / 6.0 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]);
    }
    out
}

/// Integrate from η = 0 with wall curvature `s = f''(0)`. Returns the residual `f'(η_max) − 1`
/// and, when requested, the samples.
fn integrate(s: f64, eta_max: f64, steps: usize, record: bool) -> (f64, Option<BlasiusProfile>) {
    let h = eta_max / steps as f64;
    let mut y = [0.0, 0.0, s];
    let mut prof = record.then(|| BlasiusProfile {
        eta: Vec::with_capacity(steps + 1),
        f: Vec::with_capacity(steps + 1),
        fp: Vec::with_capacity(steps + 1),
        fpp: Vec::with_capacity(steps + 1),
    });
    if let Some(p) = prof.as_mut() {
        p.eta.push(0.0);
        p.f.push(y[0]);
        p.fp.push(y[1]);
        p.fpp.push(y[2]);
    }
    for i in 0..steps {
        y = rk4(y, h);
        if let Some(p) = prof.as_mut() {
            p.eta.push((i + 1) as f64 * h);
            p.f.push(y[0]);
            p.fp.push(y[1]);
            p.fpp.push(y[2]);
        }
    }
    (y[1] - 1.0, prof)
}

/// Wall curvature `f''(0)` for the far-field condition `f'(η_max) = 1`, by bisection on
/// `[0.2, 0.6]`.
///
/// `eta_max = 10` and `steps = 20_000` resolve the value to better than 1e-6.
///
/// Terms: PH-05-008
#[must_use]
pub fn wall_curvature(eta_max: f64, steps: usize) -> f64 {
    let (mut lo, mut hi) = (0.2_f64, 0.6_f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let (r, _) = integrate(mid, eta_max, steps, false);
        if r > 0.0 {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Full profile for the solved wall curvature.
///
/// Terms: PH-05-008
#[must_use]
pub fn solve(eta_max: f64, steps: usize) -> BlasiusProfile {
    let s = wall_curvature(eta_max, steps);
    match integrate(s, eta_max, steps, true) {
        (_, Some(p)) => p,
        (_, None) => unreachable!("recording was requested"),
    }
}

impl BlasiusProfile {
    /// Similarity coordinate η where u/U first reaches `ratio` (linear interpolation).
    ///
    /// Returns `None` if the profile never reaches `ratio` on the sampled range.
    ///
    /// Terms: PH-05-008
    #[must_use]
    pub fn eta_at_ratio(&self, ratio: f64) -> Option<f64> {
        for i in 1..self.fp.len() {
            if self.fp[i - 1] < ratio && self.fp[i] >= ratio {
                let t = (ratio - self.fp[i - 1]) / (self.fp[i] - self.fp[i - 1]);
                return Some(self.eta[i - 1] + t * (self.eta[i] - self.eta[i - 1]));
            }
        }
        None
    }
}
