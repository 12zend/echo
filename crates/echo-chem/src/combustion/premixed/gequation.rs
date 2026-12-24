//! Level-set G-equation for a premixed flame front (2-D cross-section), reference scheme.
//!
//! Convention (card PH-12-007): `G > 0` in the unburned gas, `G < 0` in the burned gas, and the
//! front is `G = 0`. The equation is
//!
//! ```text
//! ∂G/∂t + u · ∇G = −S_L |∇G|
//! ```
//!
//! so a flame moves toward the unburned side (`G` decreases) at the laminar speed `S_L` relative to
//! the gas. Consequences used in the tests:
//! - a plane front `G = x − x₀` with no flow moves to `x = x₀ + S_L t`;
//! - an expanding circle `G = r − R₀` (unburned outside) has radius `R₀ + S_L t`;
//! - a stationary V-flame in a uniform flow `u = U x̂` (unburned upstream, `x → −∞`) is
//!   `G = −a x + β |y|` with `U a = S_L √(a² + β²)`. Its half-angle θ between the front and the
//!   flow axis satisfies `sin θ = S_L / U` (Bunsen-type cone, PH-12-005).
//!
//! Scheme: first-order upwind for `u · ∇G`, Godunov (Osher–Sethian) for `|∇G|` with the choice
//! for positive speed, and Heun's second-order Runge–Kutta in time. Boundaries use zero gradient.
//!
//! Terms: PH-12-007, PH-12-005

use echo_core::units::{Length, Time, Velocity};

use super::PremixedError;

/// Level set `G` on a uniform 2-D grid. Values are stored in metres.
///
/// Terms: PH-12-007
#[derive(Debug, Clone, PartialEq)]
pub struct LevelSet2d {
    nx: usize,
    ny: usize,
    h: f64,
    x0: f64,
    y0: f64,
    values: Vec<f64>,
}

impl LevelSet2d {
    /// Builds `G(x, y)` on the grid `x_i = x0 + i h`, `y_j = y0 + j h`.
    ///
    /// Terms: PH-12-007
    pub fn from_fn(
        nx: usize,
        ny: usize,
        spacing: Length,
        origin: (Length, Length),
        g: impl Fn(f64, f64) -> f64,
    ) -> Result<Self, PremixedError> {
        let h = spacing.value();
        if nx < 3 || ny < 3 {
            return Err(PremixedError::InvalidParameter(
                "at least 3 nodes per direction",
            ));
        }
        if !(h.is_finite() && h > 0.0) {
            return Err(PremixedError::InvalidParameter("spacing must be positive"));
        }
        let (x0, y0) = (origin.0.value(), origin.1.value());
        let mut values = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                values.push(g(x0 + i as f64 * h, y0 + j as f64 * h));
            }
        }
        Ok(Self {
            nx,
            ny,
            h,
            x0,
            y0,
            values,
        })
    }

    /// Value of `G` at node `(i, j)`, in metres.
    ///
    /// Terms: PH-12-007
    pub fn value(&self, i: usize, j: usize) -> Length {
        Length::new(self.values[self.index(i, j)])
    }

    /// Position `(x, y)` of node `(i, j)`.
    ///
    /// Terms: PH-12-007
    pub fn position(&self, i: usize, j: usize) -> (Length, Length) {
        (
            Length::new(self.x0 + i as f64 * self.h),
            Length::new(self.y0 + j as f64 * self.h),
        )
    }

    fn index(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    /// Right-hand side `−u·∇G − S |∇G|` at node `(i, j)`, in metres per second.
    fn rhs(&self, i: usize, j: usize, speed: f64, u: f64, v: f64, values: &[f64]) -> f64 {
        let get = |ii: isize, jj: isize| {
            let ci = ii.clamp(0, self.nx as isize - 1) as usize;
            let cj = jj.clamp(0, self.ny as isize - 1) as usize;
            values[cj * self.nx + ci]
        };
        let (ii, jj) = (i as isize, j as isize);
        let c = get(ii, jj);
        let dxm = (c - get(ii - 1, jj)) / self.h;
        let dxp = (get(ii + 1, jj) - c) / self.h;
        let dym = (c - get(ii, jj - 1)) / self.h;
        let dyp = (get(ii, jj + 1) - c) / self.h;
        let advection =
            if u > 0.0 { u * dxm } else { u * dxp } + if v > 0.0 { v * dym } else { v * dyp };
        let grad_sq_x = dxm.max(0.0).powi(2).max(dxp.min(0.0).powi(2));
        let grad_sq_y = dym.max(0.0).powi(2).max(dyp.min(0.0).powi(2));
        let grad = (grad_sq_x + grad_sq_y).sqrt();
        -advection - speed * grad
    }

    /// Stable time step for the given speed and flow, with CFL number 0.4.
    ///
    /// Terms: PH-12-007
    pub fn stable_time_step(&self, speed: Velocity, flow: (Velocity, Velocity)) -> Time {
        let rate =
            speed.value().abs() * 2.0_f64.sqrt() + flow.0.value().abs() + flow.1.value().abs();
        Time::new(0.4 * self.h / rate.max(f64::MIN_POSITIVE))
    }

    /// Advances `G` by one Heun (RK2) step of length `dt`.
    ///
    /// Terms: PH-12-007
    pub fn step(&mut self, speed: Velocity, flow: (Velocity, Velocity), dt: Time) {
        let (s, u, v) = (speed.value(), flow.0.value(), flow.1.value());
        let dt = dt.value();
        let old = self.values.clone();
        let k1: Vec<f64> = (0..self.ny)
            .flat_map(|j| (0..self.nx).map(move |i| (i, j)))
            .map(|(i, j)| self.rhs(i, j, s, u, v, &old))
            .collect();
        let predictor: Vec<f64> = old.iter().zip(&k1).map(|(g, k)| g + dt * k).collect();
        let k2: Vec<f64> = (0..self.ny)
            .flat_map(|j| (0..self.nx).map(move |i| (i, j)))
            .map(|(i, j)| self.rhs(i, j, s, u, v, &predictor))
            .collect();
        for (idx, g) in self.values.iter_mut().enumerate() {
            *g = old[idx] + 0.5 * dt * (k1[idx] + k2[idx]);
        }
    }

    /// Position of the first sign change of `G` along row `j` (scanning in +x), found by linear
    /// interpolation. Returns `None` if there is no sign change.
    ///
    /// Terms: PH-12-007
    pub fn zero_crossing_along_row(&self, j: usize) -> Option<Length> {
        for i in 0..self.nx - 1 {
            let a = self.values[self.index(i, j)];
            let b = self.values[self.index(i + 1, j)];
            if (a > 0.0 && b <= 0.0) || (a <= 0.0 && b > 0.0) {
                let f = a / (a - b);
                return Some(Length::new(self.x0 + (i as f64 + f) * self.h));
            }
        }
        None
    }

    /// Steady-state residual `u·∇G + S|∇G|` over the interior nodes. The optional inclusive index
    /// ranges `skip_rows` (in j) and `skip_cols` (in i) are left out, for example around a kink.
    /// Returns the largest absolute residual in m s⁻¹.
    ///
    /// Terms: PH-12-007, PH-12-005
    pub fn steady_residual_max(
        &self,
        speed: Velocity,
        flow: (Velocity, Velocity),
        skip_rows: Option<(usize, usize)>,
        skip_cols: Option<(usize, usize)>,
    ) -> f64 {
        let (s, u, v) = (speed.value(), flow.0.value(), flow.1.value());
        let mut worst = 0.0_f64;
        for j in 1..self.ny - 1 {
            if skip_rows.is_some_and(|(lo, hi)| j >= lo && j <= hi) {
                continue;
            }
            for i in 1..self.nx - 1 {
                if skip_cols.is_some_and(|(lo, hi)| i >= lo && i <= hi) {
                    continue;
                }
                let r = -self.rhs(i, j, s, u, v, &self.values);
                worst = worst.max(r.abs());
            }
        }
        worst
    }
}

/// Analytic value of `G` for a V-flame: `G = −a x + β |y|` with `β = a √(U²/S² − 1)`.
///
/// Returns `None` if `U ≤ S` (no V-flame: the flame would be stationary or move upstream).
///
/// Terms: PH-12-005
pub fn v_flame_g(a: f64, speed: Velocity, flow: Velocity) -> Option<impl Fn(f64, f64) -> f64> {
    let ratio = flow.value() / speed.value();
    if ratio.is_nan() || ratio <= 1.0 {
        return None;
    }
    let beta = a * (ratio * ratio - 1.0).sqrt();
    Some(move |x: f64, y: f64| -a * x + beta * y.abs())
}

/// Half-angle θ of the V-flame front from the flow axis, `sin θ = S_L / U` (PH-12-005).
///
/// Terms: PH-12-005
pub fn v_flame_half_angle(speed: Velocity, flow: Velocity) -> Option<f64> {
    let ratio = speed.value() / flow.value();
    if ratio.is_nan() || ratio <= 0.0 || ratio >= 1.0 {
        return None;
    }
    Some(ratio.asin())
}
