//! Finite-volume shallow-water solver on a structured Cartesian grid.
//!
//! The scheme is a well-balanced hydrostatic-reconstruction scheme using HLL fluxes
//! (Audusse et al., 2004; unverified against the text), optional MUSCL/SSP-RK2 second
//! order, wet/dry handling, Manning friction and Coriolis.
//!
//! Terms: PH-05-039, PH-05-067, PH-05-068, PH-05-038

use echo_core::units::{Length, Time, Velocity, Volume};

use super::riemann::{hll_flux_x, hll_flux_y};
use super::{
    Boundaries, BoundaryCondition, Grid, ManningRoughness, ShallowWaterConfig, ShallowWaterError,
    SpatialOrder, UnitDischarge,
};

#[derive(Clone, Copy)]
struct FaceState {
    eta: f64,
    u: f64,
    v: f64,
    bed: f64,
    dry: bool,
}

/// Two-dimensional shallow-water state and solver.
///
/// Cell values are cell averages. The bed elevation `b` is fixed and stored at cell
/// centres. Depth `h` is the water column thickness; velocities are derived as
/// `u = hu / h`, `v = hv / h` for wet cells and zero for dry cells.
///
/// Terms: PH-05-039, PH-05-067, PH-05-068
#[derive(Debug, Clone)]
pub struct ShallowWater2D {
    grid: Grid,
    bed: Vec<f64>,
    h: Vec<f64>,
    hu: Vec<f64>,
    hv: Vec<f64>,
    config: ShallowWaterConfig,
}

impl ShallowWater2D {
    /// Creates a dry state on the given grid and bed.
    ///
    /// `bed` has length `grid.nx() * grid.ny()` in row-major order (`j * nx + i`).
    ///
    /// Terms: PH-05-039
    pub fn new(
        grid: Grid,
        bed: &[Length<f64>],
        config: ShallowWaterConfig,
    ) -> Result<Self, ShallowWaterError> {
        let n = grid.cell_count();
        if bed.len() != n {
            return Err(ShallowWaterError::InvalidField);
        }
        let g = config.gravity.value();
        if !g.is_finite() || g <= 0.0 {
            return Err(ShallowWaterError::InvalidConfig);
        }
        if !config.cfl.is_finite() || config.cfl <= 0.0 || config.cfl > 0.9 {
            return Err(ShallowWaterError::InvalidConfig);
        }
        let dry = config.dry_threshold.value();
        if !dry.is_finite() || dry < 0.0 {
            return Err(ShallowWaterError::InvalidConfig);
        }
        if let Some(n) = config.manning {
            if !n.value().is_finite() || n.value() < 0.0 {
                return Err(ShallowWaterError::InvalidConfig);
            }
        }
        if !config.coriolis_frequency.value().is_finite() {
            return Err(ShallowWaterError::InvalidConfig);
        }
        let mut b = Vec::with_capacity(n);
        for value in bed {
            let v = value.value();
            if !v.is_finite() {
                return Err(ShallowWaterError::InvalidField);
            }
            b.push(v);
        }
        Ok(Self {
            grid,
            bed: b,
            h: vec![0.0; n],
            hu: vec![0.0; n],
            hv: vec![0.0; n],
            config,
        })
    }

    /// Grid used by the state.
    ///
    /// Terms: PH-05-039
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Configuration.
    ///
    /// Terms: PH-05-039
    pub fn config(&self) -> &ShallowWaterConfig {
        &self.config
    }

    /// Replaces the depth field (non-negative, finite, correct length).
    ///
    /// Velocities are reset to zero.
    ///
    /// Terms: PH-05-039
    pub fn set_depth(&mut self, depth: &[Length<f64>]) -> Result<(), ShallowWaterError> {
        let n = self.h.len();
        if depth.len() != n {
            return Err(ShallowWaterError::InvalidField);
        }
        for (k, value) in depth.iter().enumerate() {
            let v = value.value();
            if !v.is_finite() || v < 0.0 {
                return Err(ShallowWaterError::InvalidField);
            }
            self.h[k] = v;
        }
        self.hu.fill(0.0);
        self.hv.fill(0.0);
        self.zero_dry_momentum();
        Ok(())
    }

    /// Sets the depth and velocity fields together.
    ///
    /// Terms: PH-05-039
    pub fn set_fields(
        &mut self,
        depth: &[Length<f64>],
        u: &[Velocity<f64>],
        v: &[Velocity<f64>],
    ) -> Result<(), ShallowWaterError> {
        let n = self.h.len();
        if depth.len() != n || u.len() != n || v.len() != n {
            return Err(ShallowWaterError::InvalidField);
        }
        for k in 0..n {
            let h = depth[k].value();
            let uu = u[k].value();
            let vv = v[k].value();
            if !h.is_finite() || h < 0.0 || !uu.is_finite() || !vv.is_finite() {
                return Err(ShallowWaterError::InvalidField);
            }
            self.h[k] = h;
            self.hu[k] = h * uu;
            self.hv[k] = h * vv;
        }
        self.zero_dry_momentum();
        Ok(())
    }

    /// Sets the velocity field, keeping the current depth. Dry cells stay at zero
    /// velocity.
    ///
    /// Terms: PH-05-039
    pub fn set_velocity(
        &mut self,
        u: &[Velocity<f64>],
        v: &[Velocity<f64>],
    ) -> Result<(), ShallowWaterError> {
        let n = self.h.len();
        if u.len() != n || v.len() != n {
            return Err(ShallowWaterError::InvalidField);
        }
        for k in 0..n {
            let uu = u[k].value();
            let vv = v[k].value();
            if !uu.is_finite() || !vv.is_finite() {
                return Err(ShallowWaterError::InvalidField);
            }
            self.hu[k] = self.h[k] * uu;
            self.hv[k] = self.h[k] * vv;
        }
        self.zero_dry_momentum();
        Ok(())
    }

    /// Sets one cell state directly.
    ///
    /// Terms: PH-05-039
    pub fn set_cell(
        &mut self,
        i: usize,
        j: usize,
        depth: Length<f64>,
        u: Velocity<f64>,
        v: Velocity<f64>,
    ) -> Result<(), ShallowWaterError> {
        let nx = self.grid.nx();
        let ny = self.grid.ny();
        if i >= nx || j >= ny {
            return Err(ShallowWaterError::InvalidField);
        }
        let h = depth.value();
        if !h.is_finite() || h < 0.0 {
            return Err(ShallowWaterError::InvalidField);
        }
        let k = j * nx + i;
        self.h[k] = h;
        self.hu[k] = h * u.value();
        self.hv[k] = h * v.value();
        if h <= self.config.dry_threshold.value() {
            self.hu[k] = 0.0;
            self.hv[k] = 0.0;
        }
        Ok(())
    }

    fn zero_dry_momentum(&mut self) {
        let dry = self.config.dry_threshold.value();
        for k in 0..self.h.len() {
            if self.h[k] <= dry {
                self.hu[k] = 0.0;
                self.hv[k] = 0.0;
            }
        }
    }

    /// Depth at cell `(i, j)`.
    ///
    /// Terms: PH-05-039
    pub fn depth_at(&self, i: usize, j: usize) -> Length<f64> {
        Length::new(self.h[j * self.grid.nx() + i])
    }

    /// Bed elevation at cell `(i, j)`.
    ///
    /// Terms: PH-05-039
    pub fn bed_at(&self, i: usize, j: usize) -> Length<f64> {
        Length::new(self.bed[j * self.grid.nx() + i])
    }

    /// Water-surface elevation `eta = h + b` at cell `(i, j)`.
    ///
    /// Terms: PH-05-039
    pub fn surface_at(&self, i: usize, j: usize) -> Length<f64> {
        Length::new(self.h[j * self.grid.nx() + i] + self.bed[j * self.grid.nx() + i])
    }

    /// Velocity at cell `(i, j)`; zero for dry cells.
    ///
    /// Terms: PH-05-039
    pub fn velocity_at(&self, i: usize, j: usize) -> (Velocity<f64>, Velocity<f64>) {
        let k = j * self.grid.nx() + i;
        let h = self.h[k];
        if h <= self.config.dry_threshold.value() || h <= 0.0 {
            (Velocity::new(0.0), Velocity::new(0.0))
        } else {
            (Velocity::new(self.hu[k] / h), Velocity::new(self.hv[k] / h))
        }
    }

    /// x discharge per unit width `h u` at cell `(i, j)`.
    ///
    /// Terms: PH-05-067, PH-05-068
    pub fn unit_discharge_x_at(&self, i: usize, j: usize) -> UnitDischarge<f64> {
        UnitDischarge::new(self.hu[j * self.grid.nx() + i])
    }

    /// y discharge per unit width `h v` at cell `(i, j)`.
    ///
    /// Terms: PH-05-067, PH-05-068
    pub fn unit_discharge_y_at(&self, i: usize, j: usize) -> UnitDischarge<f64> {
        UnitDischarge::new(self.hv[j * self.grid.nx() + i])
    }

    /// All depths as typed quantities (row-major).
    ///
    /// Terms: PH-05-039
    pub fn depths(&self) -> Vec<Length<f64>> {
        self.h.iter().map(|&v| Length::new(v)).collect()
    }

    /// Minimum cell depth.
    ///
    /// Terms: PH-05-039
    pub fn min_depth(&self) -> Length<f64> {
        // Length::new(0.0) is retained if the state is empty, but non-empty grids always
        // have at least one cell.
        let mut m = f64::INFINITY;
        for &h in &self.h {
            if h < m {
                m = h;
            }
        }
        Length::new(if m.is_finite() { m } else { 0.0 })
    }

    /// Total water volume `sum h dx dy` over all cells.
    ///
    /// Terms: PH-05-039
    pub fn total_mass(&self) -> Volume<f64> {
        let dx = self.grid.dx().value();
        let dy = self.grid.dy().value();
        let sum: f64 = self.h.iter().sum();
        Volume::new(sum * dx * dy)
    }

    /// Maximum wave speed `|u| + sqrt(g h)` (x or y component) over wet cells.
    ///
    /// Terms: PH-05-039
    pub fn max_speed(&self) -> Velocity<f64> {
        let g = self.config.gravity.value();
        let dry = self.config.dry_threshold.value();
        let mut m = 0.0_f64;
        for k in 0..self.h.len() {
            let h = self.h[k];
            if h <= dry {
                continue;
            }
            let u = (self.hu[k] / h).abs();
            let v = (self.hv[k] / h).abs();
            let c = (g * h).sqrt();
            m = m.max(u + c).max(v + c);
        }
        Velocity::new(m)
    }

    /// Largest stable time step from the current CFL configuration and state.
    ///
    /// Returns infinity if the domain is dry.
    ///
    /// Terms: PH-05-039
    pub fn max_stable_dt(&self) -> Time<f64> {
        let g = self.config.gravity.value();
        let dry = self.config.dry_threshold.value();
        let dx = self.grid.dx().value();
        let dy = self.grid.dy().value();
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        for k in 0..self.h.len() {
            let h = self.h[k];
            if h <= dry {
                continue;
            }
            let u = (self.hu[k] / h).abs();
            let v = (self.hv[k] / h).abs();
            let c = (g * h).sqrt();
            max_x = max_x.max((u + c) / dx);
            max_y = max_y.max((v + c) / dy);
        }
        let denom = max_x + max_y;
        if denom <= 0.0 {
            Time::new(f64::INFINITY)
        } else {
            Time::new(self.config.cfl / denom)
        }
    }

    /// Advances by `dt` with one second-order step.
    ///
    /// Without friction this is the SSP-RK2 (Heun) scheme. Manning friction is stiff in thin water
    /// (its rate `k = g n² |u| / h^{4/3}` grows without bound as `h → 0`), so the discharge uses a
    /// linearly implicit form with a rate `k` fixed over the step and `x = k Δt`:
    /// `q₁ = q + Δt f(q) / (1 + x)`, `q' = q₁ + Δt [N(q₁) − N(q)] / (2 (1 + x)²)`,
    /// `N(q) = f(q) + 2 k q` (`2k` is the slope of the quadratic friction along the flow).
    /// Expanding in `Δt` shows second order for any `k`. The form is Heun's at `k = 0`, keeps a
    /// steady state (`f = 0`) exactly, and its first stage is the exact solution `q/(1 + x)` of
    /// friction alone, so thin water slows down without reversing. `k` is the larger of the rates at
    /// the start and at the first stage, so a front that enters a dry cell is covered.
    ///
    /// # Errors
    /// [`ShallowWaterError::InvalidTimeStep`] for a non-positive step, and for a step so large that
    /// a depth becomes negative or a value stops being finite. The state is then unchanged.
    ///
    /// Terms: PH-05-039
    pub fn step(&mut self, dt: Time<f64>) -> Result<(), ShallowWaterError> {
        let dt_v = dt.value();
        if !dt_v.is_finite() || dt_v <= 0.0 {
            return Err(ShallowWaterError::InvalidTimeStep);
        }
        let n = self.h.len();
        let (mut f_h, mut f_hu, mut f_hv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        self.compute_rhs(&mut f_h, &mut f_hu, &mut f_hv);

        let mut rate = self.friction_rate(&self.h, &self.hu, &self.hv);
        let stage = |rate: &[f64]| {
            let (mut h, mut hu, mut hv) = (self.h.clone(), self.hu.clone(), self.hv.clone());
            for k in 0..n {
                let weight = dt_v / (1.0 + rate[k] * dt_v);
                h[k] += dt_v * f_h[k];
                hu[k] += weight * f_hu[k];
                hv[k] += weight * f_hv[k];
            }
            (h, hu, hv)
        };
        let (mut h1, mut hu1, mut hv1) = stage(&rate);
        self.settle(&mut h1, &mut hu1, &mut hv1)?;
        if self.config.manning.is_some() {
            let first = self.friction_rate(&h1, &hu1, &hv1);
            for (r, r1) in rate.iter_mut().zip(first) {
                *r = r.max(r1);
            }
            (h1, hu1, hv1) = stage(&rate);
            self.settle(&mut h1, &mut hu1, &mut hv1)?;
        }

        let (mut g_h, mut g_hu, mut g_hv) = (vec![0.0; n], vec![0.0; n], vec![0.0; n]);
        self.compute_rhs_into(&h1, &hu1, &hv1, &mut g_h, &mut g_hu, &mut g_hv);
        let (mut h2, mut hu2, mut hv2) = (h1.clone(), hu1.clone(), hv1.clone());
        for k in 0..n {
            h2[k] = 0.5 * (self.h[k] + h1[k] + dt_v * g_h[k]);
            let weight = 0.5 * dt_v / (1.0 + rate[k] * dt_v).powi(2);
            let slope = 2.0 * rate[k];
            hu2[k] += weight * (g_hu[k] - f_hu[k] + slope * (hu1[k] - self.hu[k]));
            hv2[k] += weight * (g_hv[k] - f_hv[k] + slope * (hv1[k] - self.hv[k]));
        }
        self.settle(&mut h2, &mut hu2, &mut hv2)?;
        (self.h, self.hu, self.hv) = (h2, hu2, hv2);
        Ok(())
    }

    /// Manning friction rate `k = g n² |u| / h^{4/3}` per cell (1/s), 0 in dry cells.
    fn friction_rate(&self, h: &[f64], hu: &[f64], hv: &[f64]) -> Vec<f64> {
        let Some(roughness) = self.config.manning.map(ManningRoughness::value) else {
            return vec![0.0; h.len()];
        };
        let g = self.config.gravity.value();
        let dry = self.config.dry_threshold.value();
        (0..h.len())
            .map(|k| {
                if h[k] <= dry {
                    0.0
                } else {
                    let speed = hu[k].hypot(hv[k]) / h[k];
                    g * roughness * roughness * speed / h[k].powf(4.0 / 3.0)
                }
            })
            .collect()
    }

    /// Advances for a physical duration using adaptive CFL stepping.
    ///
    /// Terms: PH-05-039
    pub fn advance(&mut self, duration: Time<f64>) -> Result<(), ShallowWaterError> {
        let total = duration.value();
        if !total.is_finite() || total < 0.0 {
            return Err(ShallowWaterError::InvalidTimeStep);
        }
        let mut remaining = total;
        while remaining > 0.0 {
            let dt_max = self.max_stable_dt().value();
            let dt = if dt_max.is_infinite() {
                remaining
            } else {
                dt_max.min(remaining)
            };
            if !dt.is_finite() || dt <= 0.0 {
                return Err(ShallowWaterError::InvalidTimeStep);
            }
            // Fast draining at a wet/dry edge can need a shorter step than the CFL condition gives.
            let mut dt = dt;
            let mut halvings = 0;
            while let Err(error) = self.step(Time::new(dt)) {
                halvings += 1;
                if halvings > 30 {
                    return Err(error);
                }
                dt *= 0.5;
            }
            remaining -= dt;
            if remaining <= 1.0e-14 * total.max(1.0) {
                break;
            }
        }
        Ok(())
    }

    /// Removes depths below zero at rounding level and the momentum of dry cells. A larger negative
    /// depth or a non-finite value means the step was too long: that is an error, because setting
    /// the depth to zero would create water.
    fn settle(
        &self,
        h: &mut [f64],
        hu: &mut [f64],
        hv: &mut [f64],
    ) -> Result<(), ShallowWaterError> {
        let deepest = h.iter().copied().fold(0.0_f64, f64::max);
        for k in 0..h.len() {
            if !(h[k].is_finite() && hu[k].is_finite() && hv[k].is_finite())
                || h[k] < -1.0e-14 * deepest
            {
                return Err(ShallowWaterError::InvalidTimeStep);
            }
            h[k] = h[k].max(0.0);
            if h[k] <= self.config.dry_threshold.value() {
                hu[k] = 0.0;
                hv[k] = 0.0;
            }
        }
        Ok(())
    }

    fn compute_rhs(&self, rhs_h: &mut [f64], rhs_hu: &mut [f64], rhs_hv: &mut [f64]) {
        let h = self.h.clone();
        let hu = self.hu.clone();
        let hv = self.hv.clone();
        self.compute_rhs_into(&h, &hu, &hv, rhs_h, rhs_hu, rhs_hv);
    }

    fn compute_rhs_into(
        &self,
        h: &[f64],
        hu: &[f64],
        hv: &[f64],
        rhs_h: &mut [f64],
        rhs_hu: &mut [f64],
        rhs_hv: &mut [f64],
    ) {
        let nx = self.grid.nx();
        let ny = self.grid.ny();
        let dx = self.grid.dx().value();
        let dy = self.grid.dy().value();
        let g = self.config.gravity.value();
        let dry_tol = self.config.dry_threshold.value();
        let boundaries = self.config.boundaries;
        let n = nx * ny;

        rhs_h.fill(0.0);
        rhs_hu.fill(0.0);
        rhs_hv.fill(0.0);

        let mut eta = vec![0.0; n];
        let mut u = vec![0.0; n];
        let mut v = vec![0.0; n];
        let mut dry = vec![false; n];
        for k in 0..n {
            let hk = h[k];
            eta[k] = hk + self.bed[k];
            if hk <= dry_tol {
                dry[k] = true;
            } else {
                u[k] = hu[k] / hk;
                v[k] = hv[k] / hk;
            }
        }

        let mut sx_eta = vec![0.0; n];
        let mut sx_u = vec![0.0; n];
        let mut sx_v = vec![0.0; n];
        let mut sy_eta = vec![0.0; n];
        let mut sy_u = vec![0.0; n];
        let mut sy_v = vec![0.0; n];
        let mut sx_b = vec![0.0; n];
        let mut sy_b = vec![0.0; n];
        if self.config.order == SpatialOrder::Second {
            for j in 0..ny {
                for i in 0..nx {
                    let k = j * nx + i;
                    let left = neighbor_x(i, j, -1, nx, boundaries, &eta, &u, &v, &self.bed, &dry);
                    let right = neighbor_x(i, j, 1, nx, boundaries, &eta, &u, &v, &self.bed, &dry);
                    if !dry[k] && !left.dry && !right.dry {
                        sx_b[k] = mc_slope(self.bed[k] - left.bed, right.bed - self.bed[k]);
                        sx_eta[k] = mc_slope(eta[k] - left.eta, right.eta - eta[k]);
                        sx_u[k] = mc_slope(u[k] - left.u, right.u - u[k]);
                        sx_v[k] = mc_slope(v[k] - left.v, right.v - v[k]);
                    }
                    let below =
                        neighbor_y(i, j, -1, nx, ny, boundaries, &eta, &u, &v, &self.bed, &dry);
                    let above =
                        neighbor_y(i, j, 1, nx, ny, boundaries, &eta, &u, &v, &self.bed, &dry);
                    if !dry[k] && !below.dry && !above.dry {
                        sy_b[k] = mc_slope(self.bed[k] - below.bed, above.bed - self.bed[k]);
                        sy_eta[k] = mc_slope(eta[k] - below.eta, above.eta - eta[k]);
                        sy_u[k] = mc_slope(u[k] - below.u, above.u - u[k]);
                        sy_v[k] = mc_slope(v[k] - below.v, above.v - v[k]);
                    }
                }
            }
            // One-sided slopes at non-periodic boundaries keep second-order accuracy
            // on smooth flows there. Lake-at-rest balance is retained because the
            // hydrostatic reconstruction adds the partial-cell bed at every face.
            for j in 0..ny {
                for i in 0..nx {
                    let k = j * nx + i;
                    if dry[k] {
                        continue;
                    }
                    if nx > 1 && i == 0 && boundaries.west == BoundaryCondition::Transmissive {
                        let r = k + 1;
                        if !dry[r] {
                            sx_b[k] = self.bed[r] - self.bed[k];
                            sx_eta[k] = eta[r] - eta[k];
                            sx_u[k] = u[r] - u[k];
                            sx_v[k] = v[r] - v[k];
                        }
                    }
                    if nx > 1 && i + 1 == nx && boundaries.east == BoundaryCondition::Transmissive {
                        let l = k - 1;
                        if !dry[l] {
                            sx_b[k] = self.bed[k] - self.bed[l];
                            sx_eta[k] = eta[k] - eta[l];
                            sx_u[k] = u[k] - u[l];
                            sx_v[k] = v[k] - v[l];
                        }
                    }
                    if ny > 1 && j == 0 && boundaries.south == BoundaryCondition::Transmissive {
                        let t = k + nx;
                        if !dry[t] {
                            sy_b[k] = self.bed[t] - self.bed[k];
                            sy_eta[k] = eta[t] - eta[k];
                            sy_u[k] = u[t] - u[k];
                            sy_v[k] = v[t] - v[k];
                        }
                    }
                    if ny > 1 && j + 1 == ny && boundaries.north == BoundaryCondition::Transmissive
                    {
                        let b = k - nx;
                        if !dry[b] {
                            sy_b[k] = self.bed[k] - self.bed[b];
                            sy_eta[k] = eta[k] - eta[b];
                            sy_u[k] = u[k] - u[b];
                            sy_v[k] = v[k] - v[b];
                        }
                    }
                }
            }
        }

        // Internal x faces.
        for j in 0..ny {
            for i in 0..nx.saturating_sub(1) {
                let l = j * nx + i;
                let r = l + 1;
                let (fl, fr) = hll_flux_x(
                    eta[l] + 0.5 * sx_eta[l],
                    u[l] + 0.5 * sx_u[l],
                    v[l] + 0.5 * sx_v[l],
                    self.bed[l] + 0.5 * sx_b[l],
                    eta[r] - 0.5 * sx_eta[r],
                    u[r] - 0.5 * sx_u[r],
                    v[r] - 0.5 * sx_v[r],
                    self.bed[r] - 0.5 * sx_b[r],
                    g,
                    dry_tol,
                );
                add_x(
                    &mut rhs_h[l],
                    &mut rhs_hu[l],
                    &mut rhs_hv[l],
                    &fl,
                    -1.0 / dx,
                );
                add_x(&mut rhs_h[r], &mut rhs_hu[r], &mut rhs_hv[r], &fr, 1.0 / dx);
            }
        }
        // Internal y faces.
        for j in 0..ny.saturating_sub(1) {
            for i in 0..nx {
                let b = j * nx + i;
                let t = b + nx;
                let (fl, fr) = hll_flux_y(
                    eta[b] + 0.5 * sy_eta[b],
                    u[b] + 0.5 * sy_u[b],
                    v[b] + 0.5 * sy_v[b],
                    self.bed[b] + 0.5 * sy_b[b],
                    eta[t] - 0.5 * sy_eta[t],
                    u[t] - 0.5 * sy_u[t],
                    v[t] - 0.5 * sy_v[t],
                    self.bed[t] - 0.5 * sy_b[t],
                    g,
                    dry_tol,
                );
                add_y(
                    &mut rhs_h[b],
                    &mut rhs_hu[b],
                    &mut rhs_hv[b],
                    &fl,
                    -1.0 / dy,
                );
                add_y(&mut rhs_h[t], &mut rhs_hu[t], &mut rhs_hv[t], &fr, 1.0 / dy);
            }
        }

        // West / East boundary faces.
        for j in 0..ny {
            // West.
            let k = j * nx;
            match boundaries.west {
                BoundaryCondition::Closed => {
                    let eta_f = eta[k] - 0.5 * sx_eta[k];
                    let h_f = (eta_f - (self.bed[k] - 0.5 * sx_b[k])).max(0.0);
                    let p = 0.5 * g * h_f * h_f;
                    rhs_hu[k] += p / dx;
                }
                BoundaryCondition::Transmissive => {
                    let h_f = (eta[k] - 0.5 * sx_eta[k] - (self.bed[k] - 0.5 * sx_b[k])).max(0.0);
                    let u_f = u[k] - 0.5 * sx_u[k];
                    let v_f = v[k] - 0.5 * sx_v[k];
                    let f = flux_x_at(h_f, u_f, v_f, g);
                    add_x(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, 1.0 / dx);
                }
                BoundaryCondition::Sea { surface, inflow } => {
                    let bed_f = self.bed[k] - 0.5 * sx_b[k];
                    let (_, f) = hll_flux_x(
                        surface.value(),
                        inflow.value(),
                        0.0,
                        bed_f,
                        eta[k] - 0.5 * sx_eta[k],
                        u[k] - 0.5 * sx_u[k],
                        v[k] - 0.5 * sx_v[k],
                        bed_f,
                        g,
                        dry_tol,
                    );
                    add_x(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, 1.0 / dx);
                }
                BoundaryCondition::Periodic => {}
            }
            // East.
            let i = nx - 1;
            let k = j * nx + i;
            match boundaries.east {
                BoundaryCondition::Closed => {
                    let eta_f = eta[k] + 0.5 * sx_eta[k];
                    let h_f = (eta_f - (self.bed[k] + 0.5 * sx_b[k])).max(0.0);
                    let p = 0.5 * g * h_f * h_f;
                    rhs_hu[k] -= p / dx;
                }
                BoundaryCondition::Transmissive => {
                    let h_f = (eta[k] + 0.5 * sx_eta[k] - (self.bed[k] + 0.5 * sx_b[k])).max(0.0);
                    let u_f = u[k] + 0.5 * sx_u[k];
                    let v_f = v[k] + 0.5 * sx_v[k];
                    let f = flux_x_at(h_f, u_f, v_f, g);
                    add_x(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, -1.0 / dx);
                }
                BoundaryCondition::Sea { surface, inflow } => {
                    let bed_f = self.bed[k] + 0.5 * sx_b[k];
                    let (f, _) = hll_flux_x(
                        eta[k] + 0.5 * sx_eta[k],
                        u[k] + 0.5 * sx_u[k],
                        v[k] + 0.5 * sx_v[k],
                        bed_f,
                        surface.value(),
                        -inflow.value(),
                        0.0,
                        bed_f,
                        g,
                        dry_tol,
                    );
                    add_x(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, -1.0 / dx);
                }
                BoundaryCondition::Periodic => {
                    let left_k = j * nx + nx - 1;
                    let right_k = j * nx;
                    let (fl, fr) = hll_flux_x(
                        eta[left_k] + 0.5 * sx_eta[left_k],
                        u[left_k] + 0.5 * sx_u[left_k],
                        v[left_k] + 0.5 * sx_v[left_k],
                        self.bed[left_k] + 0.5 * sx_b[left_k],
                        eta[right_k] - 0.5 * sx_eta[right_k],
                        u[right_k] - 0.5 * sx_u[right_k],
                        v[right_k] - 0.5 * sx_v[right_k],
                        self.bed[right_k] - 0.5 * sx_b[right_k],
                        g,
                        dry_tol,
                    );
                    add_x(
                        &mut rhs_h[left_k],
                        &mut rhs_hu[left_k],
                        &mut rhs_hv[left_k],
                        &fl,
                        -1.0 / dx,
                    );
                    add_x(
                        &mut rhs_h[right_k],
                        &mut rhs_hu[right_k],
                        &mut rhs_hv[right_k],
                        &fr,
                        1.0 / dx,
                    );
                }
            }
        }

        // South / North boundary faces.
        for i in 0..nx {
            // South.
            let k = i;
            match boundaries.south {
                BoundaryCondition::Closed => {
                    let eta_f = eta[k] - 0.5 * sy_eta[k];
                    let h_f = (eta_f - (self.bed[k] - 0.5 * sy_b[k])).max(0.0);
                    let p = 0.5 * g * h_f * h_f;
                    rhs_hv[k] += p / dy;
                }
                BoundaryCondition::Transmissive => {
                    let h_f = (eta[k] - 0.5 * sy_eta[k] - (self.bed[k] - 0.5 * sy_b[k])).max(0.0);
                    let u_f = u[k] - 0.5 * sy_u[k];
                    let v_f = v[k] - 0.5 * sy_v[k];
                    let f = flux_y_at(h_f, u_f, v_f, g);
                    add_y(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, 1.0 / dy);
                }
                BoundaryCondition::Sea { surface, inflow } => {
                    let bed_f = self.bed[k] - 0.5 * sy_b[k];
                    let (_, f) = hll_flux_y(
                        surface.value(),
                        0.0,
                        inflow.value(),
                        bed_f,
                        eta[k] - 0.5 * sy_eta[k],
                        u[k] - 0.5 * sy_u[k],
                        v[k] - 0.5 * sy_v[k],
                        bed_f,
                        g,
                        dry_tol,
                    );
                    add_y(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, 1.0 / dy);
                }
                BoundaryCondition::Periodic => {}
            }
            // North.
            let j = ny - 1;
            let k = j * nx + i;
            match boundaries.north {
                BoundaryCondition::Closed => {
                    let eta_f = eta[k] + 0.5 * sy_eta[k];
                    let h_f = (eta_f - (self.bed[k] + 0.5 * sy_b[k])).max(0.0);
                    let p = 0.5 * g * h_f * h_f;
                    rhs_hv[k] -= p / dy;
                }
                BoundaryCondition::Transmissive => {
                    let h_f = (eta[k] + 0.5 * sy_eta[k] - (self.bed[k] + 0.5 * sy_b[k])).max(0.0);
                    let u_f = u[k] + 0.5 * sy_u[k];
                    let v_f = v[k] + 0.5 * sy_v[k];
                    let f = flux_y_at(h_f, u_f, v_f, g);
                    add_y(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, -1.0 / dy);
                }
                BoundaryCondition::Sea { surface, inflow } => {
                    let bed_f = self.bed[k] + 0.5 * sy_b[k];
                    let (f, _) = hll_flux_y(
                        eta[k] + 0.5 * sy_eta[k],
                        u[k] + 0.5 * sy_u[k],
                        v[k] + 0.5 * sy_v[k],
                        bed_f,
                        surface.value(),
                        0.0,
                        -inflow.value(),
                        bed_f,
                        g,
                        dry_tol,
                    );
                    add_y(&mut rhs_h[k], &mut rhs_hu[k], &mut rhs_hv[k], &f, -1.0 / dy);
                }
                BoundaryCondition::Periodic => {
                    let below_k = (ny - 1) * nx + i;
                    let above_k = i;
                    let (fl, fr) = hll_flux_y(
                        eta[below_k] + 0.5 * sy_eta[below_k],
                        u[below_k] + 0.5 * sy_u[below_k],
                        v[below_k] + 0.5 * sy_v[below_k],
                        self.bed[below_k] + 0.5 * sy_b[below_k],
                        eta[above_k] - 0.5 * sy_eta[above_k],
                        u[above_k] - 0.5 * sy_u[above_k],
                        v[above_k] - 0.5 * sy_v[above_k],
                        self.bed[above_k] - 0.5 * sy_b[above_k],
                        g,
                        dry_tol,
                    );
                    add_y(
                        &mut rhs_h[below_k],
                        &mut rhs_hu[below_k],
                        &mut rhs_hv[below_k],
                        &fl,
                        -1.0 / dy,
                    );
                    add_y(
                        &mut rhs_h[above_k],
                        &mut rhs_hu[above_k],
                        &mut rhs_hv[above_k],
                        &fr,
                        1.0 / dy,
                    );
                }
            }
        }

        // Bed-slope source (second order reconstruction of b). The hydrostatic
        // reconstruction already makes the pressure flux well balanced; this source
        // cancels the reconstructed bed gradient exactly for a lake at rest.
        for k in 0..n {
            rhs_hu[k] -= g * h[k] * sx_b[k] / dx;
            rhs_hv[k] -= g * h[k] * sy_b[k] / dy;
        }

        // Source terms: Manning friction and Coriolis.
        let manning = self.config.manning.map(ManningRoughness::value);
        let coriolis = self.config.coriolis_frequency.value();
        for k in 0..n {
            let hk = h[k];
            if hk <= dry_tol {
                continue;
            }
            if let Some(n_m) = manning {
                if n_m > 0.0 {
                    let speed = (hu[k] * hu[k] + hv[k] * hv[k]).sqrt() / hk;
                    let coeff = g * n_m * n_m * speed / hk.powf(4.0 / 3.0);
                    rhs_hu[k] -= coeff * hu[k];
                    rhs_hv[k] -= coeff * hv[k];
                }
            }
            if coriolis != 0.0 {
                rhs_hu[k] += coriolis * hv[k];
                rhs_hv[k] -= coriolis * hu[k];
            }
        }
    }
}

fn mc_slope(a: f64, b: f64) -> f64 {
    if a * b <= 0.0 {
        0.0
    } else {
        let s = a.signum();
        let m = (2.0 * a.abs()).min(2.0 * b.abs()).min(0.5 * (a + b).abs());
        s * m
    }
}

#[allow(clippy::too_many_arguments)]
fn neighbor_x(
    i: usize,
    j: usize,
    dir: i32,
    nx: usize,
    boundaries: Boundaries,
    eta: &[f64],
    u: &[f64],
    v: &[f64],
    bed: &[f64],
    dry: &[bool],
) -> FaceState {
    let (ii, flip) = if dir < 0 {
        if i > 0 {
            (i - 1, false)
        } else {
            match boundaries.west {
                BoundaryCondition::Closed => (0, true),
                BoundaryCondition::Transmissive | BoundaryCondition::Sea { .. } => (0, false),
                BoundaryCondition::Periodic => (nx - 1, false),
            }
        }
    } else if i + 1 < nx {
        (i + 1, false)
    } else {
        match boundaries.east {
            BoundaryCondition::Closed => (nx - 1, true),
            BoundaryCondition::Transmissive | BoundaryCondition::Sea { .. } => (nx - 1, false),
            BoundaryCondition::Periodic => (0, false),
        }
    };
    let k = j * nx + ii;
    FaceState {
        eta: eta[k],
        u: if flip { -u[k] } else { u[k] },
        v: v[k],
        bed: bed[k],
        dry: dry[k],
    }
}

#[allow(clippy::too_many_arguments)]
fn neighbor_y(
    i: usize,
    j: usize,
    dir: i32,
    nx: usize,
    ny: usize,
    boundaries: Boundaries,
    eta: &[f64],
    u: &[f64],
    v: &[f64],
    bed: &[f64],
    dry: &[bool],
) -> FaceState {
    let (jj, flip) = if dir < 0 {
        if j > 0 {
            (j - 1, false)
        } else {
            match boundaries.south {
                BoundaryCondition::Closed => (0, true),
                BoundaryCondition::Transmissive | BoundaryCondition::Sea { .. } => (0, false),
                BoundaryCondition::Periodic => (ny - 1, false),
            }
        }
    } else if j + 1 < ny {
        (j + 1, false)
    } else {
        match boundaries.north {
            BoundaryCondition::Closed => (ny - 1, true),
            BoundaryCondition::Transmissive | BoundaryCondition::Sea { .. } => (ny - 1, false),
            BoundaryCondition::Periodic => (0, false),
        }
    };
    let k = jj * nx + i;
    FaceState {
        eta: eta[k],
        u: u[k],
        v: if flip { -v[k] } else { v[k] },
        bed: bed[k],
        dry: dry[k],
    }
}

fn flux_x_at(h: f64, u: f64, v: f64, g: f64) -> [f64; 3] {
    if h <= 0.0 {
        return [0.0; 3];
    }
    [h * u, h * u * u + 0.5 * g * h * h, h * u * v]
}

fn flux_y_at(h: f64, u: f64, v: f64, g: f64) -> [f64; 3] {
    if h <= 0.0 {
        return [0.0; 3];
    }
    [h * v, h * u * v, h * v * v + 0.5 * g * h * h]
}

fn add_x(rhs_h: &mut f64, rhs_hu: &mut f64, rhs_hv: &mut f64, f: &[f64; 3], scale: f64) {
    *rhs_h += scale * f[0];
    *rhs_hu += scale * f[1];
    *rhs_hv += scale * f[2];
}

fn add_y(rhs_h: &mut f64, rhs_hu: &mut f64, rhs_hv: &mut f64, f: &[f64; 3], scale: f64) {
    *rhs_h += scale * f[0];
    *rhs_hu += scale * f[1];
    *rhs_hv += scale * f[2];
}
