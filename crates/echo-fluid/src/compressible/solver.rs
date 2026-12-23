//! Finite-volume solvers for the 1-D and 2-D ideal-gas Euler equations.
//!
//! Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016
//!
//! Uniform Cartesian grids, MUSCL reconstruction on primitive variables with
//! selectable slope limiters, HLLC numerical flux (HLLE fallback for
//! non-physical star states), and SSP-RK2/RK3 time integration. Boundary
//! conditions: periodic, transmissive (zero-gradient), and reflective inviscid
//! wall. The 2-D sweeps use `rayon` over rows/columns, but every cell's update
//! is a fixed-order arithmetic combination, so results are bitwise identical
//! for any thread count.

use echo_core::units::{Density, Dimensionless, Length, Pressure, Time, Velocity};

use rayon::prelude::*;

use super::flux::{hllc_flux_local, hlle_flux_local, physical_flux_local};
use super::{
    CompressibleError, ConservativeState1D, ConservativeState2D, GladstoneDale, IdealGas, State1D,
    State2D, require_positive,
};

/// Boundary condition on a domain side.
///
/// Terms: PH-05-012, PH-05-015
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BoundaryCondition {
    /// Periodic wrap (must be selected on both sides of the axis).
    Periodic,
    /// Zero-gradient outflow/inflow extrapolation.
    Transmissive,
    /// Inviscid impermeable wall (zero mass and energy flux).
    Reflective,
}

/// Slope limiter used by the MUSCL reconstruction.
///
/// Terms: PH-05-012, PH-05-015
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limiter {
    /// First-order reconstruction (zero slopes).
    None,
    /// Minmod limiter.
    Minmod,
    /// Monotonized central (MC) limiter.
    Mc,
    /// Van Leer harmonic limiter.
    VanLeer,
}

/// Time integration scheme.
///
/// Terms: PH-05-012
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeIntegrator {
    /// Second-order strong-stability-preserving Runge-Kutta (Heun).
    SspRk2,
    /// Third-order strong-stability-preserving Runge-Kutta.
    SspRk3,
}

/// Numerical scheme settings.
///
/// Terms: PH-05-012
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Scheme {
    /// Slope limiter for the second-order reconstruction.
    pub limiter: Limiter,
    /// Time integrator.
    pub integrator: TimeIntegrator,
}

impl Scheme {
    /// Creates a scheme.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn new(limiter: Limiter, integrator: TimeIntegrator) -> Self {
        Self {
            limiter,
            integrator,
        }
    }
}

impl Default for Scheme {
    fn default() -> Self {
        Self {
            limiter: Limiter::Mc,
            integrator: TimeIntegrator::SspRk3,
        }
    }
}

/// Gladstone-Dale linear refractive-index relation `n = 1 + K rho`.
///
/// `K` is the Gladstone-Dale constant in m^3 kg^-1. The relation is a
/// phenomenological linearisation for gases; its numerical value is a caller
/// parameter (not hardcoded here).
///
/// Terms: PH-05-012
#[must_use]
pub fn refractive_index(density: Density, gladstone_dale: GladstoneDale) -> Dimensionless {
    Dimensionless::new(1.0 + density.value() * gladstone_dale.value())
}

#[inline]
fn limited_slope(limiter: Limiter, dl: f64, dr: f64) -> f64 {
    match limiter {
        Limiter::None => 0.0,
        Limiter::Minmod => {
            if dl * dr <= 0.0 {
                0.0
            } else if dl > 0.0 {
                dl.min(dr)
            } else {
                -((-dl).min(-dr))
            }
        }
        Limiter::Mc => {
            if dl * dr <= 0.0 {
                0.0
            } else {
                let central = 0.5 * (dl + dr);
                let magnitude = central.abs().min(2.0 * dl.abs()).min(2.0 * dr.abs());
                if central >= 0.0 {
                    magnitude
                } else {
                    -magnitude
                }
            }
        }
        Limiter::VanLeer => {
            if dl * dr <= 0.0 {
                0.0
            } else {
                2.0 * dl * dr / (dl + dr)
            }
        }
    }
}

fn sanitize_prim_1d(reconstructed: [f64; 3], fallback: [f64; 3]) -> [f64; 3] {
    let ok = reconstructed.iter().all(|v| v.is_finite())
        && reconstructed[0] > 0.0
        && reconstructed[2] > 0.0;
    if ok { reconstructed } else { fallback }
}

fn sanitize_prim_2d(reconstructed: [f64; 4], fallback: [f64; 4]) -> [f64; 4] {
    let ok = reconstructed.iter().all(|v| v.is_finite())
        && reconstructed[0] > 0.0
        && reconstructed[3] > 0.0;
    if ok { reconstructed } else { fallback }
}

fn add_scaled_3(base: [f64; 3], delta: [f64; 3], half: f64, sign: f64) -> [f64; 3] {
    [
        base[0] + sign * half * delta[0],
        base[1] + sign * half * delta[1],
        base[2] + sign * half * delta[2],
    ]
}

fn add_scaled_4(base: [f64; 4], delta: [f64; 4], half: f64, sign: f64) -> [f64; 4] {
    [
        base[0] + sign * half * delta[0],
        base[1] + sign * half * delta[1],
        base[2] + sign * half * delta[2],
        base[3] + sign * half * delta[3],
    ]
}

fn mirror_normal_1d(prim: [f64; 3]) -> [f64; 3] {
    [prim[0], -prim[1], prim[2]]
}

fn mirror_u_2d(prim: [f64; 4]) -> [f64; 4] {
    [prim[0], -prim[1], prim[2], prim[3]]
}

fn mirror_v_2d(prim: [f64; 4]) -> [f64; 4] {
    [prim[0], prim[1], -prim[2], prim[3]]
}

fn physical_flux_1d(gamma: f64, prim: [f64; 3]) -> [f64; 3] {
    let f4 = physical_flux_local(gamma, [prim[0], prim[1], 0.0, prim[2]]);
    [f4[0], f4[1], f4[3]]
}

fn riemann_flux_1d(gamma: f64, left: [f64; 3], right: [f64; 3], hlle_only: bool) -> [f64; 3] {
    let l = [left[0], left[1], 0.0, left[2]];
    let r = [right[0], right[1], 0.0, right[2]];
    let f4 = if hlle_only {
        hlle_flux_local(gamma, l, r)
    } else {
        hllc_flux_local(gamma, l, r)
    };
    [f4[0], f4[1], f4[3]]
}

/// One-dimensional compressible Euler solver on a uniform grid.
///
/// Terms: PH-05-012, PH-05-015, PH-05-016
#[derive(Debug, Clone)]
pub struct Solver1D {
    gas: IdealGas,
    nx: usize,
    dx: f64,
    bc_left: BoundaryCondition,
    bc_right: BoundaryCondition,
    periodic: bool,
    u: Vec<[f64; 3]>,
    time: f64,
}

impl Solver1D {
    /// Creates a 1-D solver with a uniform initial state.
    ///
    /// Terms: PH-05-012
    pub fn new(
        gas: IdealGas,
        nx: usize,
        length: Length,
        initial: State1D,
        bc_left: BoundaryCondition,
        bc_right: BoundaryCondition,
    ) -> Result<Self, CompressibleError> {
        if nx == 0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "cell count",
                reason: "must be >= 1",
            });
        }
        let l = require_positive(length.value(), "domain length")?;
        if (bc_left == BoundaryCondition::Periodic) != (bc_right == BoundaryCondition::Periodic) {
            return Err(CompressibleError::InvalidInput {
                quantity: "boundary conditions",
                reason: "periodic must be set on both ends of an axis",
            });
        }
        let q = gas_conserved_1d(&gas, initial)?;
        Ok(Self {
            gas,
            nx,
            dx: l / nx as f64,
            bc_left,
            bc_right,
            periodic: bc_left == BoundaryCondition::Periodic,
            u: vec![q; nx],
            time: 0.0,
        })
    }

    /// Number of cells.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn cells(&self) -> usize {
        self.nx
    }

    /// Cell width, m.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn cell_width(&self) -> Length {
        Length::new(self.dx)
    }

    /// Current simulation time, s.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Sets one cell from a primitive state.
    ///
    /// Terms: PH-05-012
    pub fn set_state(&mut self, index: usize, state: State1D) -> Result<(), CompressibleError> {
        if index >= self.nx {
            return Err(CompressibleError::InvalidInput {
                quantity: "cell index",
                reason: "out of range",
            });
        }
        self.u[index] = gas_conserved_1d(&self.gas, state)?;
        Ok(())
    }

    /// Sets all cells from primitive states (length must equal `cells()`).
    ///
    /// Terms: PH-05-012
    pub fn set_states(&mut self, states: &[State1D]) -> Result<(), CompressibleError> {
        if states.len() != self.nx {
            return Err(CompressibleError::InvalidInput {
                quantity: "state slice length",
                reason: "must equal the number of cells",
            });
        }
        let mut converted = Vec::with_capacity(self.nx);
        for &state in states {
            converted.push(gas_conserved_1d(&self.gas, state)?);
        }
        self.u = converted;
        Ok(())
    }

    /// Primitive state of one cell.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn state(&self, index: usize) -> State1D {
        conserved_to_state_1d(&self.gas, self.u[index])
    }

    /// Primitive states of all cells.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn states(&self) -> Vec<State1D> {
        self.u
            .iter()
            .map(|&q| conserved_to_state_1d(&self.gas, q))
            .collect()
    }

    /// Cell densities, kg m^-3.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn densities(&self) -> Vec<Density> {
        self.u.iter().map(|q| Density::new(q[0])).collect()
    }

    /// Cell pressures, Pa.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn pressures(&self) -> Vec<Pressure> {
        self.u
            .iter()
            .map(|q| Pressure::new(self.gas.pressure_from_conserved_1d(q)))
            .collect()
    }

    /// Conservative densities of all cells.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn conserved_densities(&self) -> Vec<ConservativeState1D> {
        self.u
            .iter()
            .map(|q| ConservativeState1D {
                density: Density::new(q[0]),
                momentum: super::MomentumDensity::new(q[1]),
                total_energy: super::EnergyDensity::new(q[2]),
            })
            .collect()
    }

    /// Refractive-index field `n = 1 + K rho` from the current density.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn refractive_index_field(&self, gladstone_dale: GladstoneDale) -> Vec<Dimensionless> {
        self.u
            .iter()
            .map(|q| refractive_index(Density::new(q[0]), gladstone_dale))
            .collect()
    }

    /// Largest signal speed `max(|u| + a)` over the cells, m/s.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn max_signal_speed(&self) -> Velocity {
        let mut max_speed = 0.0_f64;
        for q in &self.u {
            let rho = q[0];
            let u = q[1] / rho;
            let p = self.gas.pressure_from_conserved_1d(q);
            let a = (self.gas.gamma * p / rho).max(0.0).sqrt();
            let speed = u.abs() + a;
            if speed > max_speed {
                max_speed = speed;
            }
        }
        Velocity::new(max_speed)
    }

    /// CFL-limited time step `dt = CFL dx / max(|u| + a)`.
    ///
    /// Terms: PH-05-012
    pub fn stable_dt(&self, cfl: Dimensionless) -> Result<Time, CompressibleError> {
        let c = cfl.value();
        if !c.is_finite() || c <= 0.0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "CFL number",
                reason: "must be finite and > 0",
            });
        }
        let speed = self.max_signal_speed().value();
        if !speed.is_finite() || speed <= 0.0 {
            return Err(CompressibleError::NonPhysicalState {
                operation: "stable time step",
            });
        }
        Ok(Time::new(c * self.dx / speed))
    }

    /// Advances one step with a fixed time step.
    ///
    /// Terms: PH-05-012, PH-05-015
    pub fn step(&mut self, dt: Time, scheme: &Scheme) -> Result<(), CompressibleError> {
        let d = dt.value();
        if !d.is_finite() || d <= 0.0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "time step",
                reason: "must be finite and > 0",
            });
        }
        let next = self.advance_state(d, scheme)?;
        self.u = next;
        self.time += d;
        Ok(())
    }

    fn advance_state(&self, dt: f64, scheme: &Scheme) -> Result<Vec<[f64; 3]>, CompressibleError> {
        if !is_physical_1d(&self.gas, &self.u) {
            return Err(CompressibleError::NonPhysicalState {
                operation: "Solver1D stage input",
            });
        }
        match scheme.integrator {
            TimeIntegrator::SspRk2 => {
                let u0 = &self.u;
                let l0 = self.rhs_robust(u0, scheme.limiter, dt)?;
                let u1 = combine_1d(u0, u0, &l0, 1.0, dt);
                let l1 = self.rhs_robust(&u1, scheme.limiter, dt)?;
                let mut out = Vec::with_capacity(self.nx);
                for i in 0..self.nx {
                    let mut q = [0.0; 3];
                    for k in 0..3 {
                        q[k] = 0.5 * (u0[i][k] + u1[i][k] + dt * l1[i][k]);
                    }
                    out.push(q);
                }
                if !is_physical_1d(&self.gas, &out) {
                    return Err(CompressibleError::NonPhysicalState {
                        operation: "Solver1D SSP-RK2 update",
                    });
                }
                Ok(out)
            }
            TimeIntegrator::SspRk3 => {
                let u0 = &self.u;
                let l0 = self.rhs_robust(u0, scheme.limiter, dt)?;
                let u1 = combine_1d(u0, u0, &l0, 1.0, dt);
                let l1 = self.rhs_robust(&u1, scheme.limiter, dt)?;
                let u2 = combine_1d(u0, &u1, &l1, 0.25, dt);
                let l2 = self.rhs_robust(&u2, scheme.limiter, dt)?;
                let mut out = Vec::with_capacity(self.nx);
                for i in 0..self.nx {
                    let mut q = [0.0; 3];
                    for k in 0..3 {
                        q[k] = (1.0 / 3.0) * u0[i][k] + (2.0 / 3.0) * (u2[i][k] + dt * l2[i][k]);
                    }
                    out.push(q);
                }
                if !is_physical_1d(&self.gas, &out) {
                    return Err(CompressibleError::NonPhysicalState {
                        operation: "Solver1D SSP-RK3 update",
                    });
                }
                Ok(out)
            }
        }
    }

    /// Computes an RHS, falling back to first-order HLLE if a stage update from
    /// this base would be non-physical.
    fn rhs_robust(
        &self,
        base: &[[f64; 3]],
        limiter: Limiter,
        dt: f64,
    ) -> Result<Vec<[f64; 3]>, CompressibleError> {
        let rhs = self.rhs_1d(base, limiter, false, false)?;
        if self.forward_euler_physical(base, &rhs, dt) {
            return Ok(rhs);
        }
        let fallback = self.rhs_1d(base, Limiter::None, true, true)?;
        if self.forward_euler_physical(base, &fallback, dt) {
            Ok(fallback)
        } else {
            Err(CompressibleError::NonPhysicalState {
                operation: "Solver1D stage with HLLE fallback",
            })
        }
    }

    fn forward_euler_physical(&self, base: &[[f64; 3]], rhs: &[[f64; 3]], dt: f64) -> bool {
        let mut candidate = Vec::with_capacity(self.nx);
        for i in 0..self.nx {
            let mut q = [0.0; 3];
            for k in 0..3 {
                q[k] = base[i][k] + dt * rhs[i][k];
            }
            candidate.push(q);
        }
        is_physical_1d(&self.gas, &candidate)
    }

    fn rhs_1d(
        &self,
        conserved: &[[f64; 3]],
        limiter: Limiter,
        first_order: bool,
        hlle_only: bool,
    ) -> Result<Vec<[f64; 3]>, CompressibleError> {
        let n = self.nx;
        let mut prim = Vec::with_capacity(n);
        for q in conserved {
            let p = self.gas.primitive_from_conserved_1d(q).ok_or(
                CompressibleError::NonPhysicalState {
                    operation: "Solver1D reconstruction input",
                },
            )?;
            prim.push(p);
        }
        let slopes = if first_order {
            vec![[0.0; 3]; n]
        } else {
            slopes_1d(&prim, limiter, self.bc_left, self.bc_right, self.periodic)
        };
        let left_face = |i: usize| {
            let rec = add_scaled_3(prim[i], slopes[i], 0.5, -1.0);
            sanitize_prim_1d(rec, prim[i])
        };
        let right_face = |i: usize| {
            let rec = add_scaled_3(prim[i], slopes[i], 0.5, 1.0);
            sanitize_prim_1d(rec, prim[i])
        };

        let gamma = self.gas.gamma;
        let mut face = vec![[0.0; 3]; n + 1];
        if self.periodic {
            for (k, slot) in face.iter_mut().enumerate().take(n).skip(1) {
                *slot = riemann_flux_1d(gamma, right_face(k - 1), left_face(k), hlle_only);
            }
            let wrap = riemann_flux_1d(gamma, right_face(n - 1), left_face(0), hlle_only);
            face[0] = wrap;
            face[n] = wrap;
        } else {
            for (k, slot) in face.iter_mut().enumerate().take(n).skip(1) {
                *slot = riemann_flux_1d(gamma, right_face(k - 1), left_face(k), hlle_only);
            }
            face[0] = match self.bc_left {
                BoundaryCondition::Transmissive => physical_flux_1d(gamma, left_face(0)),
                BoundaryCondition::Reflective => {
                    let mut p_wall = left_face(0)[2];
                    if !p_wall.is_finite() || p_wall <= 0.0 {
                        p_wall = prim[0][2];
                    }
                    [0.0, p_wall, 0.0]
                }
                BoundaryCondition::Periodic => unreachable!(),
            };
            face[n] = match self.bc_right {
                BoundaryCondition::Transmissive => physical_flux_1d(gamma, right_face(n - 1)),
                BoundaryCondition::Reflective => {
                    let mut p_wall = right_face(n - 1)[2];
                    if !p_wall.is_finite() || p_wall <= 0.0 {
                        p_wall = prim[n - 1][2];
                    }
                    [0.0, p_wall, 0.0]
                }
                BoundaryCondition::Periodic => unreachable!(),
            };
        }

        let mut rhs = vec![[0.0; 3]; n];
        let inv_dx = 1.0 / self.dx;
        for i in 0..n {
            for k in 0..3 {
                rhs[i][k] = -(face[i + 1][k] - face[i][k]) * inv_dx;
            }
        }
        Ok(rhs)
    }

    /// Runs until `end_time` using the CFL-limited adaptive time step.
    ///
    /// Returns the number of steps performed.
    ///
    /// Terms: PH-05-012, PH-05-015
    pub fn run_to_time(
        &mut self,
        end_time: Time,
        cfl: Dimensionless,
        scheme: &Scheme,
    ) -> Result<usize, CompressibleError> {
        let end = end_time.value();
        if !end.is_finite() || end < self.time {
            return Err(CompressibleError::InvalidInput {
                quantity: "end time",
                reason: "must be finite and >= current time",
            });
        }
        let mut steps = 0_usize;
        while self.time < end {
            let mut dt = self.stable_dt(cfl)?.value();
            let remaining = end - self.time;
            let hit_end = dt >= remaining;
            if hit_end {
                dt = remaining;
            }
            loop {
                match self.advance_state(dt, scheme) {
                    Ok(next) => {
                        self.u = next;
                        self.time = if dt == remaining { end } else { self.time + dt };
                        break;
                    }
                    Err(CompressibleError::NonPhysicalState { .. }) => {
                        dt *= 0.5;
                        if dt <= 1.0e-15 * remaining.max(1.0e-300) {
                            return Err(CompressibleError::NonPhysicalState {
                                operation: "Solver1D run_to_time step reduction",
                            });
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            steps += 1;
            if steps > 10_000_000 {
                return Err(CompressibleError::NotConverged {
                    procedure: "Solver1D run_to_time",
                });
            }
        }
        Ok(steps)
    }
}

fn slopes_1d(
    prim: &[[f64; 3]],
    limiter: Limiter,
    bc_left: BoundaryCondition,
    bc_right: BoundaryCondition,
    periodic: bool,
) -> Vec<[f64; 3]> {
    let n = prim.len();
    let left_ghost = if periodic {
        prim[n - 1]
    } else {
        match bc_left {
            BoundaryCondition::Transmissive => prim[0],
            BoundaryCondition::Reflective => mirror_normal_1d(prim[0]),
            BoundaryCondition::Periodic => prim[n - 1],
        }
    };
    let right_ghost = if periodic {
        prim[0]
    } else {
        match bc_right {
            BoundaryCondition::Transmissive => prim[n - 1],
            BoundaryCondition::Reflective => mirror_normal_1d(prim[n - 1]),
            BoundaryCondition::Periodic => prim[0],
        }
    };
    let mut slopes = Vec::with_capacity(n);
    for i in 0..n {
        let left = if i == 0 { left_ghost } else { prim[i - 1] };
        let right = if i + 1 == n { right_ghost } else { prim[i + 1] };
        let center = prim[i];
        let mut s = [0.0; 3];
        for k in 0..3 {
            s[k] = limited_slope(limiter, center[k] - left[k], right[k] - center[k]);
        }
        slopes.push(s);
    }
    slopes
}

fn combine_1d(
    u0: &[[f64; 3]],
    base: &[[f64; 3]],
    rhs: &[[f64; 3]],
    coefficient: f64,
    dt: f64,
) -> Vec<[f64; 3]> {
    let n = u0.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut q = [0.0; 3];
        for k in 0..3 {
            if coefficient == 1.0 {
                q[k] = base[i][k] + dt * rhs[i][k];
            } else {
                q[k] = (1.0 - coefficient) * u0[i][k] + coefficient * (base[i][k] + dt * rhs[i][k]);
            }
        }
        out.push(q);
    }
    out
}

fn gas_conserved_1d(gas: &IdealGas, state: State1D) -> Result<[f64; 3], CompressibleError> {
    let rho = require_positive(state.density.value(), "density")?;
    let p = require_positive(state.pressure.value(), "pressure")?;
    let u = state.velocity.value();
    if !u.is_finite() {
        return Err(CompressibleError::InvalidInput {
            quantity: "velocity",
            reason: "must be finite",
        });
    }
    Ok([rho, rho * u, gas.total_energy_density_1d(rho, u, p)])
}

fn conserved_to_state_1d(gas: &IdealGas, q: [f64; 3]) -> State1D {
    let rho = q[0];
    State1D::new(
        Density::new(rho),
        Velocity::new(q[1] / rho),
        Pressure::new(gas.pressure_from_conserved_1d(&q)),
    )
}

fn is_physical_1d(gas: &IdealGas, u: &[[f64; 3]]) -> bool {
    for q in u {
        if !q.iter().all(|v| v.is_finite()) || q[0] <= 0.0 {
            return false;
        }
        let p = gas.pressure_from_conserved_1d(q);
        if !p.is_finite() || p <= 0.0 {
            return false;
        }
    }
    true
}

/// Two-dimensional compressible Euler solver on a uniform Cartesian grid.
///
/// Terms: PH-05-012, PH-05-014, PH-05-015, PH-05-016
#[derive(Debug, Clone)]
pub struct Solver2D {
    gas: IdealGas,
    nx: usize,
    ny: usize,
    dx: f64,
    dy: f64,
    // [x = (left, right), y = (bottom, top)]
    bc: [[BoundaryCondition; 2]; 2],
    periodic_x: bool,
    periodic_y: bool,
    u: Vec<[f64; 4]>,
    time: f64,
}

impl Solver2D {
    /// Creates a 2-D solver with a uniform initial state.
    ///
    /// `boundaries` is `[[left, right], [bottom, top]]`.
    ///
    /// Terms: PH-05-012
    pub fn new(
        gas: IdealGas,
        nx: usize,
        ny: usize,
        length_x: Length,
        length_y: Length,
        initial: State2D,
        boundaries: [[BoundaryCondition; 2]; 2],
    ) -> Result<Self, CompressibleError> {
        if nx == 0 || ny == 0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "cell count",
                reason: "must be >= 1 in each direction",
            });
        }
        let lx = require_positive(length_x.value(), "domain length x")?;
        let ly = require_positive(length_y.value(), "domain length y")?;
        for pair in &boundaries {
            if (pair[0] == BoundaryCondition::Periodic) != (pair[1] == BoundaryCondition::Periodic)
            {
                return Err(CompressibleError::InvalidInput {
                    quantity: "boundary conditions",
                    reason: "periodic must be set on both ends of an axis",
                });
            }
        }
        let q = gas_conserved_2d(&gas, initial)?;
        Ok(Self {
            gas,
            nx,
            ny,
            dx: lx / nx as f64,
            dy: ly / ny as f64,
            bc: boundaries,
            periodic_x: boundaries[0][0] == BoundaryCondition::Periodic,
            periodic_y: boundaries[1][0] == BoundaryCondition::Periodic,
            u: vec![q; nx * ny],
            time: 0.0,
        })
    }

    /// Grid dimensions `(nx, ny)`.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn dimensions(&self) -> (usize, usize) {
        (self.nx, self.ny)
    }

    /// Current simulation time, s.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// Sets one cell from a primitive state.
    ///
    /// Terms: PH-05-012
    pub fn set_state(
        &mut self,
        i: usize,
        j: usize,
        state: State2D,
    ) -> Result<(), CompressibleError> {
        if i >= self.nx || j >= self.ny {
            return Err(CompressibleError::InvalidInput {
                quantity: "cell index",
                reason: "out of range",
            });
        }
        self.u[j * self.nx + i] = gas_conserved_2d(&self.gas, state)?;
        Ok(())
    }

    /// Sets all cells from a row-major slice (`j * nx + i`).
    ///
    /// Terms: PH-05-012
    pub fn set_states(&mut self, states: &[State2D]) -> Result<(), CompressibleError> {
        if states.len() != self.nx * self.ny {
            return Err(CompressibleError::InvalidInput {
                quantity: "state slice length",
                reason: "must equal nx * ny",
            });
        }
        let mut converted = Vec::with_capacity(self.nx * self.ny);
        for &state in states {
            converted.push(gas_conserved_2d(&self.gas, state)?);
        }
        self.u = converted;
        Ok(())
    }

    /// Primitive state of cell `(i, j)`.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn state(&self, i: usize, j: usize) -> State2D {
        conserved_to_state_2d(&self.gas, self.u[j * self.nx + i])
    }

    /// Primitive states of all cells in row-major order (`j * nx + i`).
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn states(&self) -> Vec<State2D> {
        self.u
            .iter()
            .map(|&q| conserved_to_state_2d(&self.gas, q))
            .collect()
    }

    /// Cell densities in row-major order, kg m^-3.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn densities(&self) -> Vec<Density> {
        self.u.iter().map(|q| Density::new(q[0])).collect()
    }

    /// Cell pressures in row-major order, Pa.
    ///
    /// Terms: PH-05-012, PH-05-015
    #[must_use]
    pub fn pressures(&self) -> Vec<Pressure> {
        self.u
            .iter()
            .map(|q| Pressure::new(self.gas.pressure_from_conserved_2d(q)))
            .collect()
    }

    /// Conservative densities of all cells in row-major order.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn conserved_densities(&self) -> Vec<ConservativeState2D> {
        self.u
            .iter()
            .map(|q| ConservativeState2D {
                density: Density::new(q[0]),
                momentum_x: super::MomentumDensity::new(q[1]),
                momentum_y: super::MomentumDensity::new(q[2]),
                total_energy: super::EnergyDensity::new(q[3]),
            })
            .collect()
    }

    /// Refractive-index field `n = 1 + K rho` in row-major order.
    ///
    /// Terms: PH-05-012
    #[must_use]
    pub fn refractive_index_field(&self, gladstone_dale: GladstoneDale) -> Vec<Dimensionless> {
        self.u
            .iter()
            .map(|q| refractive_index(Density::new(q[0]), gladstone_dale))
            .collect()
    }

    /// CFL-limited time step for the two-dimensional grid.
    ///
    /// `dt = CFL / max_cell[(|u|+a)/dx + (|v|+a)/dy]`.
    ///
    /// Terms: PH-05-012
    pub fn stable_dt(&self, cfl: Dimensionless) -> Result<Time, CompressibleError> {
        let c = cfl.value();
        if !c.is_finite() || c <= 0.0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "CFL number",
                reason: "must be finite and > 0",
            });
        }
        let mut max_rate = 0.0_f64;
        for q in &self.u {
            let rho = q[0];
            let u = q[1] / rho;
            let v = q[2] / rho;
            let p = self.gas.pressure_from_conserved_2d(q);
            let a = (self.gas.gamma * p / rho).max(0.0).sqrt();
            let rate = (u.abs() + a) / self.dx + (v.abs() + a) / self.dy;
            if rate > max_rate {
                max_rate = rate;
            }
        }
        if !max_rate.is_finite() || max_rate <= 0.0 {
            return Err(CompressibleError::NonPhysicalState {
                operation: "stable time step",
            });
        }
        Ok(Time::new(c / max_rate))
    }

    /// Advances one step with a fixed time step.
    ///
    /// Terms: PH-05-012, PH-05-015
    pub fn step(&mut self, dt: Time, scheme: &Scheme) -> Result<(), CompressibleError> {
        let d = dt.value();
        if !d.is_finite() || d <= 0.0 {
            return Err(CompressibleError::InvalidInput {
                quantity: "time step",
                reason: "must be finite and > 0",
            });
        }
        let next = self.advance_state(d, scheme)?;
        self.u = next;
        self.time += d;
        Ok(())
    }

    fn advance_state(&self, dt: f64, scheme: &Scheme) -> Result<Vec<[f64; 4]>, CompressibleError> {
        if !is_physical_2d(&self.gas, &self.u) {
            return Err(CompressibleError::NonPhysicalState {
                operation: "Solver2D stage input",
            });
        }
        match scheme.integrator {
            TimeIntegrator::SspRk2 => {
                let u0 = &self.u;
                let l0 = self.rhs_robust(u0, scheme.limiter, dt)?;
                let u1 = combine_2d(u0, u0, &l0, 1.0, dt);
                let l1 = self.rhs_robust(&u1, scheme.limiter, dt)?;
                let mut out = Vec::with_capacity(self.nx * self.ny);
                for i in 0..self.u.len() {
                    let mut q = [0.0; 4];
                    for k in 0..4 {
                        q[k] = 0.5 * (u0[i][k] + u1[i][k] + dt * l1[i][k]);
                    }
                    out.push(q);
                }
                if !is_physical_2d(&self.gas, &out) {
                    return Err(CompressibleError::NonPhysicalState {
                        operation: "Solver2D SSP-RK2 update",
                    });
                }
                Ok(out)
            }
            TimeIntegrator::SspRk3 => {
                let u0 = &self.u;
                let l0 = self.rhs_robust(u0, scheme.limiter, dt)?;
                let u1 = combine_2d(u0, u0, &l0, 1.0, dt);
                let l1 = self.rhs_robust(&u1, scheme.limiter, dt)?;
                let u2 = combine_2d(u0, &u1, &l1, 0.25, dt);
                let l2 = self.rhs_robust(&u2, scheme.limiter, dt)?;
                let mut out = Vec::with_capacity(self.nx * self.ny);
                for i in 0..self.u.len() {
                    let mut q = [0.0; 4];
                    for k in 0..4 {
                        q[k] = (1.0 / 3.0) * u0[i][k] + (2.0 / 3.0) * (u2[i][k] + dt * l2[i][k]);
                    }
                    out.push(q);
                }
                if !is_physical_2d(&self.gas, &out) {
                    return Err(CompressibleError::NonPhysicalState {
                        operation: "Solver2D SSP-RK3 update",
                    });
                }
                Ok(out)
            }
        }
    }

    fn rhs_robust(
        &self,
        base: &[[f64; 4]],
        limiter: Limiter,
        dt: f64,
    ) -> Result<Vec<[f64; 4]>, CompressibleError> {
        let rhs = self.rhs_2d(base, limiter, false, false)?;
        if self.forward_euler_physical(base, &rhs, dt) {
            return Ok(rhs);
        }
        let fallback = self.rhs_2d(base, Limiter::None, true, true)?;
        if self.forward_euler_physical(base, &fallback, dt) {
            Ok(fallback)
        } else {
            Err(CompressibleError::NonPhysicalState {
                operation: "Solver2D stage with HLLE fallback",
            })
        }
    }

    fn forward_euler_physical(&self, base: &[[f64; 4]], rhs: &[[f64; 4]], dt: f64) -> bool {
        let mut candidate = Vec::with_capacity(base.len());
        for i in 0..base.len() {
            let mut q = [0.0; 4];
            for k in 0..4 {
                q[k] = base[i][k] + dt * rhs[i][k];
            }
            candidate.push(q);
        }
        is_physical_2d(&self.gas, &candidate)
    }

    fn rhs_2d(
        &self,
        conserved: &[[f64; 4]],
        limiter: Limiter,
        first_order: bool,
        hlle_only: bool,
    ) -> Result<Vec<[f64; 4]>, CompressibleError> {
        let nx = self.nx;
        let ny = self.ny;
        let gamma = self.gas.gamma;
        let mut prim = Vec::with_capacity(nx * ny);
        for q in conserved {
            let p = self.gas.primitive_from_conserved_2d(q).ok_or(
                CompressibleError::NonPhysicalState {
                    operation: "Solver2D reconstruction input",
                },
            )?;
            prim.push(p);
        }
        let (sx, sy) = if first_order {
            (vec![[0.0; 4]; nx * ny], vec![[0.0; 4]; nx * ny])
        } else {
            slopes_2d(
                &prim,
                nx,
                ny,
                limiter,
                self.bc[0][0],
                self.bc[0][1],
                self.bc[1][0],
                self.bc[1][1],
                self.periodic_x,
                self.periodic_y,
            )
        };

        // x-face fluxes: row-major, stride nx+1.
        let mut fx = vec![[0.0; 4]; ny * (nx + 1)];
        fx.par_chunks_mut(nx + 1).enumerate().for_each(|(j, row)| {
            let base = j * nx;
            let left_state = |i: usize| {
                let rec = add_scaled_4(prim[base + i], sx[base + i], 0.5, -1.0);
                sanitize_prim_2d(rec, prim[base + i])
            };
            let right_state = |i: usize| {
                let rec = add_scaled_4(prim[base + i], sx[base + i], 0.5, 1.0);
                sanitize_prim_2d(rec, prim[base + i])
            };
            for (k, slot) in row.iter_mut().enumerate().take(nx).skip(1) {
                let l = right_state(k - 1);
                let r = left_state(k);
                *slot = if hlle_only {
                    hlle_flux_local(gamma, l, r)
                } else {
                    hllc_flux_local(gamma, l, r)
                };
            }
            if self.periodic_x {
                let l = right_state(nx - 1);
                let r = left_state(0);
                let wrap = if hlle_only {
                    hlle_flux_local(gamma, l, r)
                } else {
                    hllc_flux_local(gamma, l, r)
                };
                row[0] = wrap;
                row[nx] = wrap;
            } else {
                row[0] = match self.bc[0][0] {
                    BoundaryCondition::Transmissive => {
                        let st = left_state(0);
                        physical_flux_local(gamma, st)
                    }
                    BoundaryCondition::Reflective => {
                        let mut p_wall = left_state(0)[3];
                        if !p_wall.is_finite() || p_wall <= 0.0 {
                            p_wall = prim[base][3];
                        }
                        [0.0, p_wall, 0.0, 0.0]
                    }
                    BoundaryCondition::Periodic => unreachable!(),
                };
                row[nx] = match self.bc[0][1] {
                    BoundaryCondition::Transmissive => {
                        let st = right_state(nx - 1);
                        physical_flux_local(gamma, st)
                    }
                    BoundaryCondition::Reflective => {
                        let mut p_wall = right_state(nx - 1)[3];
                        if !p_wall.is_finite() || p_wall <= 0.0 {
                            p_wall = prim[base + nx - 1][3];
                        }
                        [0.0, p_wall, 0.0, 0.0]
                    }
                    BoundaryCondition::Periodic => unreachable!(),
                };
            }
        });

        // y-face fluxes stored column-major, stride ny+1.
        let mut fy = vec![[0.0; 4]; nx * (ny + 1)];
        fy.par_chunks_mut(ny + 1).enumerate().for_each(|(i, col)| {
            // Map global primitive [rho, u, v, p] to y-normal local
            // [rho, v, u, p]; map local flux back to global order.
            let to_local = |p: [f64; 4]| [p[0], p[2], p[1], p[3]];
            let map_back = |f: [f64; 4]| [f[0], f[2], f[1], f[3]];
            let bottom_state = |j: usize| {
                let idx = j * nx + i;
                let rec = add_scaled_4(prim[idx], sy[idx], 0.5, 1.0);
                sanitize_prim_2d(rec, prim[idx])
            };
            let top_state = |j: usize| {
                let idx = j * nx + i;
                let rec = add_scaled_4(prim[idx], sy[idx], 0.5, -1.0);
                sanitize_prim_2d(rec, prim[idx])
            };
            for (j, slot) in col.iter_mut().enumerate().take(ny).skip(1) {
                let l = to_local(bottom_state(j - 1));
                let r = to_local(top_state(j));
                let floc = if hlle_only {
                    hlle_flux_local(gamma, l, r)
                } else {
                    hllc_flux_local(gamma, l, r)
                };
                *slot = map_back(floc);
            }
            if self.periodic_y {
                let l = to_local(bottom_state(ny - 1));
                let r = to_local(top_state(0));
                let floc = if hlle_only {
                    hlle_flux_local(gamma, l, r)
                } else {
                    hllc_flux_local(gamma, l, r)
                };
                let wrap = map_back(floc);
                col[0] = wrap;
                col[ny] = wrap;
            } else {
                col[0] = match self.bc[1][0] {
                    BoundaryCondition::Transmissive => {
                        let st = to_local(top_state(0));
                        map_back(physical_flux_local(gamma, st))
                    }
                    BoundaryCondition::Reflective => {
                        let mut p_wall = top_state(0)[3];
                        if !p_wall.is_finite() || p_wall <= 0.0 {
                            p_wall = prim[i][3];
                        }
                        map_back([0.0, p_wall, 0.0, 0.0])
                    }
                    BoundaryCondition::Periodic => unreachable!(),
                };
                col[ny] = match self.bc[1][1] {
                    BoundaryCondition::Transmissive => {
                        let st = to_local(bottom_state(ny - 1));
                        map_back(physical_flux_local(gamma, st))
                    }
                    BoundaryCondition::Reflective => {
                        let mut p_wall = bottom_state(ny - 1)[3];
                        if !p_wall.is_finite() || p_wall <= 0.0 {
                            p_wall = prim[(ny - 1) * nx + i][3];
                        }
                        map_back([0.0, p_wall, 0.0, 0.0])
                    }
                    BoundaryCondition::Periodic => unreachable!(),
                };
            }
        });

        let mut rhs = vec![[0.0; 4]; nx * ny];
        let inv_dx = 1.0 / self.dx;
        let inv_dy = 1.0 / self.dy;
        rhs.par_chunks_mut(nx).enumerate().for_each(|(j, row)| {
            for (i, out) in row.iter_mut().enumerate() {
                let fx_l = fx[j * (nx + 1) + i];
                let fx_r = fx[j * (nx + 1) + i + 1];
                let fy_b = fy[i * (ny + 1) + j];
                let fy_t = fy[i * (ny + 1) + j + 1];
                for k in 0..4 {
                    out[k] = -(fx_r[k] - fx_l[k]) * inv_dx - (fy_t[k] - fy_b[k]) * inv_dy;
                }
            }
        });
        Ok(rhs)
    }

    /// Runs until `end_time` using the CFL-limited adaptive time step.
    ///
    /// Returns the number of steps performed.
    ///
    /// Terms: PH-05-012, PH-05-015
    pub fn run_to_time(
        &mut self,
        end_time: Time,
        cfl: Dimensionless,
        scheme: &Scheme,
    ) -> Result<usize, CompressibleError> {
        let end = end_time.value();
        if !end.is_finite() || end < self.time {
            return Err(CompressibleError::InvalidInput {
                quantity: "end time",
                reason: "must be finite and >= current time",
            });
        }
        let mut steps = 0_usize;
        while self.time < end {
            let mut dt = self.stable_dt(cfl)?.value();
            let remaining = end - self.time;
            let hit_end = dt >= remaining;
            if hit_end {
                dt = remaining;
            }
            loop {
                match self.advance_state(dt, scheme) {
                    Ok(next) => {
                        self.u = next;
                        self.time = if dt == remaining { end } else { self.time + dt };
                        break;
                    }
                    Err(CompressibleError::NonPhysicalState { .. }) => {
                        dt *= 0.5;
                        if dt <= 1.0e-15 * remaining.max(1.0e-300) {
                            return Err(CompressibleError::NonPhysicalState {
                                operation: "Solver2D run_to_time step reduction",
                            });
                        }
                    }
                    Err(err) => return Err(err),
                }
            }
            steps += 1;
            if steps > 10_000_000 {
                return Err(CompressibleError::NotConverged {
                    procedure: "Solver2D run_to_time",
                });
            }
        }
        Ok(steps)
    }
}

#[allow(clippy::too_many_arguments)]
fn slopes_2d(
    prim: &[[f64; 4]],
    nx: usize,
    ny: usize,
    limiter: Limiter,
    bc_left: BoundaryCondition,
    bc_right: BoundaryCondition,
    bc_bottom: BoundaryCondition,
    bc_top: BoundaryCondition,
    periodic_x: bool,
    periodic_y: bool,
) -> (Vec<[f64; 4]>, Vec<[f64; 4]>) {
    let mut sx = vec![[0.0; 4]; nx * ny];
    let mut sy = vec![[0.0; 4]; nx * ny];
    for j in 0..ny {
        for i in 0..nx {
            let idx = j * nx + i;
            let center = prim[idx];
            let left = if i > 0 {
                prim[idx - 1]
            } else if periodic_x {
                prim[j * nx + (nx - 1)]
            } else {
                match bc_left {
                    BoundaryCondition::Transmissive => center,
                    BoundaryCondition::Reflective => mirror_u_2d(center),
                    BoundaryCondition::Periodic => prim[j * nx + (nx - 1)],
                }
            };
            let right = if i + 1 < nx {
                prim[idx + 1]
            } else if periodic_x {
                prim[j * nx]
            } else {
                match bc_right {
                    BoundaryCondition::Transmissive => center,
                    BoundaryCondition::Reflective => mirror_u_2d(center),
                    BoundaryCondition::Periodic => prim[j * nx],
                }
            };
            let bottom = if j > 0 {
                prim[idx - nx]
            } else if periodic_y {
                prim[(ny - 1) * nx + i]
            } else {
                match bc_bottom {
                    BoundaryCondition::Transmissive => center,
                    BoundaryCondition::Reflective => mirror_v_2d(center),
                    BoundaryCondition::Periodic => prim[(ny - 1) * nx + i],
                }
            };
            let top = if j + 1 < ny {
                prim[idx + nx]
            } else if periodic_y {
                prim[i]
            } else {
                match bc_top {
                    BoundaryCondition::Transmissive => center,
                    BoundaryCondition::Reflective => mirror_v_2d(center),
                    BoundaryCondition::Periodic => prim[i],
                }
            };
            for k in 0..4 {
                sx[idx][k] = limited_slope(limiter, center[k] - left[k], right[k] - center[k]);
                sy[idx][k] = limited_slope(limiter, center[k] - bottom[k], top[k] - center[k]);
            }
        }
    }
    (sx, sy)
}

fn combine_2d(
    u0: &[[f64; 4]],
    base: &[[f64; 4]],
    rhs: &[[f64; 4]],
    coefficient: f64,
    dt: f64,
) -> Vec<[f64; 4]> {
    let n = u0.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let mut q = [0.0; 4];
        for k in 0..4 {
            if coefficient == 1.0 {
                q[k] = base[i][k] + dt * rhs[i][k];
            } else {
                q[k] = (1.0 - coefficient) * u0[i][k] + coefficient * (base[i][k] + dt * rhs[i][k]);
            }
        }
        out.push(q);
    }
    out
}

fn gas_conserved_2d(gas: &IdealGas, state: State2D) -> Result<[f64; 4], CompressibleError> {
    let rho = require_positive(state.density.value(), "density")?;
    let p = require_positive(state.pressure.value(), "pressure")?;
    let u = state.velocity[0].value();
    let v = state.velocity[1].value();
    if !u.is_finite() || !v.is_finite() {
        return Err(CompressibleError::InvalidInput {
            quantity: "velocity",
            reason: "must be finite",
        });
    }
    Ok([
        rho,
        rho * u,
        rho * v,
        gas.total_energy_density_2d(rho, u, v, p),
    ])
}

fn conserved_to_state_2d(gas: &IdealGas, q: [f64; 4]) -> State2D {
    let rho = q[0];
    State2D::new(
        Density::new(rho),
        [Velocity::new(q[1] / rho), Velocity::new(q[2] / rho)],
        Pressure::new(gas.pressure_from_conserved_2d(&q)),
    )
}

fn is_physical_2d(gas: &IdealGas, u: &[[f64; 4]]) -> bool {
    for q in u {
        if !q.iter().all(|v| v.is_finite()) || q[0] <= 0.0 {
            return false;
        }
        let p = gas.pressure_from_conserved_2d(q);
        if !p.is_finite() || p <= 0.0 {
            return false;
        }
    }
    true
}
