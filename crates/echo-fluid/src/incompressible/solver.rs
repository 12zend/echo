//! Time stepping, projection and diagnostics of the incompressible MAC solver.
//!
//! Terms: PH-05-001, PH-05-013, PH-05-026, PH-05-027, PH-05-028, PH-05-047

use echo_core::units::{
    Acceleration, Density, Force, Frequency, Length, Momentum, Pressure, Time, Velocity,
};

use rayon::prelude::*;

use super::cg::pcg;
use super::multigrid::Multigrid;
use super::spectral::Spectral;
use super::{FluidError, Grid, KinematicViscosity};

/// Which side of a domain axis a wall is on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Side {
    /// Lower boundary (coordinate 0).
    Low,
    /// Upper boundary (coordinate L).
    High,
}

impl Side {
    fn index(self) -> usize {
        match self {
            Self::Low => 0,
            Self::High => 1,
        }
    }
}

/// Tangential wall velocities on the non-periodic domain boundaries.
///
/// The wall-normal component of a wall velocity is ignored: walls are impermeable.
///
/// Terms: PH-05-027
#[derive(Debug, Clone, PartialEq)]
pub struct Walls {
    /// `[axis][side][component]` in m/s; the normal component of each entry is 0.
    wall: [[[f64; 3]; 2]; 3],
}

impl Default for Walls {
    fn default() -> Self {
        Self::stationary()
    }
}

impl Walls {
    /// All walls at rest (no-slip).
    #[must_use]
    pub fn stationary() -> Self {
        Self {
            wall: [[[0.0; 3]; 2]; 3],
        }
    }

    /// Set the velocity of the wall on `axis`/`side`. The normal component is discarded.
    ///
    /// Terms: PH-05-027
    pub fn set(&mut self, axis: usize, side: Side, velocity: [Velocity; 3]) {
        let mut v = [0.0; 3];
        for c in 0..3 {
            if c != axis {
                v[c] = velocity[c].value();
            }
        }
        self.wall[axis][side.index()] = v;
    }

    /// Velocity of the wall on `axis`/`side`.
    #[must_use]
    pub fn get(&self, axis: usize, side: Side) -> [Velocity; 3] {
        let v = self.wall[axis][side.index()];
        [
            Velocity::new(v[0]),
            Velocity::new(v[1]),
            Velocity::new(v[2]),
        ]
    }

    fn raw(&self, axis: usize, side: usize, c: usize) -> f64 {
        self.wall[axis][side][c]
    }
}

/// Diagnostics of one time step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Largest |∇·u| over fluid cells after the projection.
    pub max_divergence: Frequency,
    /// Iterations of the pressure solve.
    pub pressure_iterations: usize,
    /// Relative residual of the pressure solve.
    pub pressure_relative_residual: f64,
}

/// Incompressible, isothermal flow on a MAC grid.
///
/// Terms: PH-05-001, PH-05-013, PH-05-026, PH-05-027
#[derive(Debug, Clone)]
pub struct Solver {
    grid: Grid,
    rho: f64,
    nu: f64,
    walls: Walls,
    body: [f64; 3],
    solid: Vec<bool>,
    /// `active[c][flat]`: the face is an unknown (both neighbouring cells are fluid).
    active: [Vec<bool>; 3],
    /// Velocity components `u[c]`, laid out as `Grid::comp_index(c, ..)`.
    u: [Vec<f64>; 3],
    /// Multigrid hierarchy (its finest level is the pressure operator) for the current masks.
    multigrid: Multigrid,
    /// Direct solver, when asked for.
    spectral: Option<Spectral>,
    /// Darcy resistance K per cell (1/s), applied implicitly: a porous cell damps u by 1/(1 + dt K).
    darcy: Vec<f64>,
    /// Spatially varying body acceleration per face, added to the constant `body`. Empty = none.
    body_field: [Vec<f64>; 3],
    /// Kinematic pressure φ = p / ρ at cells.
    phi: Vec<f64>,
    time: f64,
    cg_rtol: f64,
    cg_max_iter: usize,
}

impl Solver {
    /// Create a solver at rest with all cells fluid, no walls motion and no body force.
    ///
    /// Terms: PH-05-013, PH-05-027
    #[must_use]
    pub fn new(grid: Grid, density: Density, nu: KinematicViscosity) -> Self {
        let cells = grid.cell_count();
        let multigrid = Multigrid::build(&grid, &vec![false; cells], None);
        let mut s = Self {
            grid,
            rho: density.value(),
            nu: nu.value(),
            walls: Walls::stationary(),
            body: [0.0; 3],
            solid: vec![false; cells],
            active: [Vec::new(), Vec::new(), Vec::new()],
            u: [Vec::new(), Vec::new(), Vec::new()],
            multigrid,
            spectral: None,
            darcy: vec![0.0; cells],
            body_field: [Vec::new(), Vec::new(), Vec::new()],
            phi: vec![0.0; cells],
            time: 0.0,
            cg_rtol: 1e-13,
            cg_max_iter: 100_000,
        };
        for c in 0..3 {
            let len: usize = s.grid.dims(c).iter().product();
            s.u[c] = vec![0.0; len];
        }
        s.refresh_masks();
        s
    }

    /// Set the wall velocities on the non-periodic domain boundaries.
    ///
    /// Terms: PH-05-027
    pub fn set_walls(&mut self, walls: Walls) {
        self.walls = walls;
        self.enforce_inactive_zero();
    }

    /// Set a constant body acceleration (e.g. gravity) acting on every fluid face.
    ///
    /// Terms: PH-05-029
    pub fn set_body_acceleration(&mut self, g: [Acceleration; 3]) {
        self.body = [g[0].value(), g[1].value(), g[2].value()];
    }

    /// Set the Darcy resistance per cell from a function of the cell centre (1/s).
    ///
    /// The resistance is applied implicitly, so any K ≥ 0 is stable. Brinkman's equation
    /// is recovered when this is combined with the viscous term.
    ///
    /// The projection uses the same face factor β = 1/(1 + dt K_face) as the predictor: the
    /// pressure equation is ∇·(β ∇δφ) = ∇·u*/dt and u = u* − dt β ∇δφ. So the divergence is zero
    /// after every step, and a resistive cell keeps its flow at the Darcy scale in a transient.
    /// With K = 0 everywhere, β = 1 and the result is bit-identical to the unresistive projection.
    ///
    /// Terms: PH-05-047
    pub fn set_darcy_resistance(&mut self, k: impl Fn([Length; 3]) -> echo_core::units::Frequency) {
        for flat in 0..self.darcy.len() {
            let c = self.grid.cell_coords(flat);
            let x = self.grid.cell_centre(c);
            let pos = [Length::new(x[0]), Length::new(x[1]), Length::new(x[2])];
            self.darcy[flat] = k(pos).value();
        }
    }

    /// Set the Darcy resistance K (1/s) of every cell from a flat array in `Grid::cell_index`
    /// order. Used when the resistance changes each step (the mushy zone of a melting material).
    ///
    /// # Panics
    /// Panics if `values` does not have one entry per cell.
    ///
    /// Terms: PH-05-047
    pub fn set_darcy_values(&mut self, values: &[f64]) {
        assert_eq!(values.len(), self.darcy.len(), "one resistance per cell");
        self.darcy.copy_from_slice(values);
    }

    /// Set a spatially varying body acceleration on the faces of component `c`, in addition to the
    /// constant body acceleration.
    ///
    /// Terms: PH-05-029
    pub fn set_body_field(&mut self, c: usize, f: impl Fn([Length; 3]) -> Acceleration) {
        let dims = self.grid.dims(c);
        let mut v = vec![0.0; self.u[c].len()];
        for (flat, slot) in v.iter_mut().enumerate() {
            let p = decode(dims, flat);
            let x = self.grid.position(c, p);
            *slot = f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])]).value();
        }
        self.body_field[c] = v;
    }

    /// Set a per-face body acceleration (m/s²) on the faces of component `c`, in the flat order of
    /// [`Solver::component_values`], in addition to the constant and field terms. Used for buoyancy,
    /// which depends on the temperature at each face. Values on faces that are not unknowns are
    /// ignored.
    ///
    /// # Panics
    /// Panics if `values` does not have one entry per face of component `c`.
    ///
    /// Terms: PH-05-029
    pub fn set_body_values(&mut self, c: usize, values: Vec<f64>) {
        assert_eq!(
            values.len(),
            self.u[c].len(),
            "one value per face of component {c}"
        );
        self.body_field[c] = values;
    }

    /// Solves the pressure directly with Fourier transforms from now on. This needs a box that is
    /// periodic along every axis, side lengths made of the factors 2, 3 and 5, and no solid cells.
    /// Steps with a Darcy resistance still use the iterative solver. Returns whether it applies.
    ///
    /// Terms: PH-05-013
    pub fn use_direct_pressure(&mut self) -> bool {
        self.spectral = if self.solid.contains(&true) {
            None
        } else {
            Spectral::new(&self.grid)
        };
        self.spectral.is_some()
    }

    /// Set the relative residual tolerance of the pressure solve (default 1e-13). Looser values
    /// speed up long runs; the divergence after a step is then about this tolerance times the size
    /// of the projection right-hand side.
    ///
    /// Terms: PH-05-013
    pub fn set_pressure_tolerance(&mut self, rtol: f64) {
        self.cg_rtol = rtol;
    }

    /// Set the solid mask (`true` = solid cell). Velocities on faces touching solid cells become 0.
    ///
    /// Known limitation: the boundary is a staircase of cells. For a circular pipe of radius
    /// 0.4 measured here, the velocity error relative to the peak is 0.165 at 16 cells across and
    /// 0.103 at 32, and the flow rate is 15 % high at 32 cells. The staircase error is first order;
    /// a cut-cell boundary is needed for higher accuracy (a separate ADR).
    ///
    /// Terms: PH-05-026
    pub fn set_solid(&mut self, mask: Vec<bool>) -> Result<(), FluidError> {
        if mask.len() != self.grid.cell_count() {
            return Err(FluidError::InvalidSolidMask {
                expected: self.grid.cell_count(),
                actual: mask.len(),
            });
        }
        self.solid = mask;
        self.refresh_masks();
        Ok(())
    }

    /// Set the velocity component `c` at every face from a function of position.
    ///
    /// Faces that are not unknowns (next to solid cells or on a wall) stay at 0.
    pub fn set_face_velocity(&mut self, c: usize, f: impl Fn([Length; 3]) -> Velocity) {
        let dims = self.grid.dims(c);
        for flat in 0..self.u[c].len() {
            let p = decode(dims, flat);
            let x = self.grid.position(c, p);
            let pos = [Length::new(x[0]), Length::new(x[1]), Length::new(x[2])];
            self.u[c][flat] = f(pos).value();
        }
        self.enforce_inactive_zero();
    }

    /// Advance by `dt`: incremental pressure-correction scheme with a Heun predictor.
    ///
    /// The predictor carries the previous pressure gradient, u* = u^n + dt (F − ∇φ^n) averaged
    /// over the two Heun stages. The projection solves ∇²δφ = ∇·u*/dt for the increment
    /// δφ = φ^{n+1} − φ^n and sets u^{n+1} = u* − dt ∇δφ. The incremental form removes the
    /// O(dt) splitting error of the non-incremental projection.
    ///
    /// # Errors
    /// Returns [`FluidError::PressureNotConverged`] if the Poisson solve fails.
    ///
    /// Terms: PH-05-013, PH-05-026, PH-05-027
    pub fn step(&mut self, dt: Time) -> Result<StepReport, FluidError> {
        let dt = dt.value();
        let g0 = self.face_gradient(&self.phi);
        let u0 = self.u.clone();
        let k1 = self.rhs(&u0);
        let mut u1 = u0.clone();
        for c in 0..3 {
            for (x, (a, b)) in u1[c].iter_mut().zip(k1[c].iter().zip(&g0[c])) {
                *x += dt * (a - b);
            }
        }
        let k2 = self.rhs(&u1);
        let mut us = u0;
        for c in 0..3 {
            for (x, ((a, b), g)) in us[c].iter_mut().zip(k1[c].iter().zip(&k2[c]).zip(&g0[c])) {
                *x += 0.5 * dt * (a + b) - dt * g;
            }
        }
        // Implicit Darcy damping of the predictor: u ← u / (1 + dt K_face), K_face averaged over the
        // two cells. The same factor β = 1/(1 + dt K_face) weights the projection correction.
        let mut beta = [
            vec![1.0; us[0].len()],
            vec![1.0; us[1].len()],
            vec![1.0; us[2].len()],
        ];
        for (c, us_c) in us.iter_mut().enumerate() {
            let dims = self.grid.dims(c);
            for (flat, value) in us_c.iter_mut().enumerate() {
                if !self.active[c][flat] {
                    continue;
                }
                let p = decode(dims, flat);
                let hi = self.cell_of_face(p);
                let lo = self.cell_before(c, p);
                let k_face = 0.5 * (self.darcy[lo] + self.darcy[hi]);
                let denom = 1.0 + dt * k_face;
                *value /= denom;
                beta[c][flat] = 1.0 / denom;
            }
        }
        let resistive = self.darcy.iter().any(|&k| k > 0.0);
        // Projection: solve ∇²δφ = ∇·u* / dt, then u = u* - dt ∇δφ.
        let div = self.divergence(&us);
        let ncell = self.grid.cell_count();
        let mut rhs = vec![0.0; ncell];
        for (flat, r) in rhs.iter_mut().enumerate() {
            if !self.solid[flat] {
                *r = -div[flat] / dt;
            }
        }
        if let (Some(direct), false) = (&self.spectral, resistive) {
            let delta = direct.solve(&rhs);
            return Ok(self.correct(us, &beta, &delta, dt, (0, 0.0)));
        }
        // With a resistance the operator has variable face coefficients, so the hierarchy is rebuilt
        // for this step; without one the cached hierarchy (all β = 1) is used.
        let owned;
        let mg: &Multigrid = if resistive {
            owned = Multigrid::build(&self.grid, &self.solid, Some(&beta));
            &owned
        } else {
            &self.multigrid
        };
        let op = mg.fine_op();
        if op.pin != usize::MAX {
            rhs[op.pin] = 0.0;
        }
        let mut delta = vec![0.0; ncell];
        let out = pcg(
            |x, y| mg.fine_op().apply(x, y),
            |r, z| mg.precondition(r, z),
            &rhs,
            &mut delta,
            self.cg_rtol,
            self.cg_max_iter,
        );
        let out = match out {
            Ok(o) => o,
            Err(o) => {
                return Err(FluidError::PressureNotConverged {
                    iterations: o.iterations,
                    relative_residual: o.relative_residual,
                });
            }
        };
        let solved = (out.iterations, out.relative_residual);
        Ok(self.correct(us, &beta, &delta, dt, solved))
    }

    /// Takes the gradient of the pressure increment off the predictor and closes the step.
    fn correct(
        &mut self,
        mut us: [Vec<f64>; 3],
        beta: &[Vec<f64>; 3],
        delta: &[f64],
        dt: f64,
        (iterations, residual): (usize, f64),
    ) -> StepReport {
        let mut phi: Vec<f64> = self.phi.iter().zip(delta).map(|(a, b)| a + b).collect();
        self.remove_fluid_mean(&mut phi);
        let gd = self.face_gradient(delta);
        for c in 0..3 {
            for ((x, g), b) in us[c].iter_mut().zip(&gd[c]).zip(&beta[c]) {
                *x -= dt * b * g;
            }
        }
        self.u = us;
        self.phi = phi;
        self.time += dt;
        let max_div = self
            .divergence(&self.u)
            .iter()
            .enumerate()
            .filter(|(flat, _)| !self.solid[*flat])
            .map(|(_, d)| d.abs())
            .fold(0.0, f64::max);
        StepReport {
            max_divergence: Frequency::new(max_div),
            pressure_iterations: iterations,
            pressure_relative_residual: residual,
        }
    }

    /// Simulated time.
    #[must_use]
    pub fn time(&self) -> Time {
        Time::new(self.time)
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Velocity component `c` at face `p` (array index of component `c`).
    #[must_use]
    pub fn face_velocity(&self, c: usize, p: [usize; 3]) -> Velocity {
        Velocity::new(self.u[c][self.grid.comp_index(c, p)])
    }

    /// Raw SI values of component `c` in array order (see [`Grid::comp_index`]).
    #[must_use]
    pub fn component_values(&self, c: usize) -> &[f64] {
        &self.u[c]
    }

    /// Cell-centred velocity (average of the two faces of each component).
    #[must_use]
    pub fn cell_velocity(&self, cell: [usize; 3]) -> [Velocity; 3] {
        let mut out = [Velocity::new(0.0); 3];
        for (c, o) in out.iter_mut().enumerate() {
            let lo = cell;
            let hi = self.cell_after(c, cell);
            *o = Velocity::new(
                0.5 * (self.u[c][self.grid.comp_index(c, lo)]
                    + self.u[c][self.grid.comp_index(c, hi)]),
            );
        }
        out
    }

    /// Pressure p = ρ φ at a cell.
    #[must_use]
    pub fn pressure(&self, cell: [usize; 3]) -> Pressure {
        Pressure::new(self.rho * self.phi[self.grid.cell_index(cell)])
    }

    /// Whether the cell is fluid.
    #[must_use]
    pub fn is_fluid(&self, cell: [usize; 3]) -> bool {
        !self.solid[self.grid.cell_index(cell)]
    }

    /// Total kinetic energy of the fluid, ∑ ½ ρ |ū|² V.
    ///
    /// Terms: PH-05-001
    #[must_use]
    pub fn kinetic_energy(&self) -> echo_core::units::Energy {
        let v = self.cell_volume();
        let mut e = 0.0;
        for flat in 0..self.grid.cell_count() {
            if self.solid[flat] {
                continue;
            }
            let cell = self.grid.cell_coords(flat);
            let uc = self.cell_velocity(cell);
            e += 0.5 * self.rho * v * uc.iter().map(|x| x.value() * x.value()).sum::<f64>();
        }
        echo_core::units::Energy::new(e)
    }

    /// Total fluid momentum, ∑ ρ ū V.
    #[must_use]
    pub fn total_momentum(&self) -> [Momentum; 3] {
        let v = self.cell_volume();
        let mut m = [0.0; 3];
        for flat in 0..self.grid.cell_count() {
            if self.solid[flat] {
                continue;
            }
            let uc = self.cell_velocity(self.grid.cell_coords(flat));
            for c in 0..3 {
                m[c] += self.rho * v * uc[c].value();
            }
        }
        [
            Momentum::new(m[0]),
            Momentum::new(m[1]),
            Momentum::new(m[2]),
        ]
    }

    /// Force exerted on the fluid by the non-periodic domain wall on `axis`/`side`.
    ///
    /// The shear is μ (u_wall − ū)/δ with δ = h/2 (the distance from the wall-adjacent
    /// cell centre), integrated over the wall cells. Solid cells are not included.
    ///
    /// Known limitation: the sum runs over all cells of the wall layer, so the two corner cells
    /// (the ends of the wall) are included. There ū is the average of a face value that is 0 on a
    /// side wall and a face value that is not, so the corner contributes a spurious ν per side. The
    /// corner is a point singularity of the lid-driven flow and the spurious part grows only
    /// logarithmically with refinement. Closed momentum budgets should use the face values of the
    /// interior columns instead (see the cavity budget test); this function is a diagnostic.
    ///
    /// Terms: PH-05-027
    #[must_use]
    pub fn domain_wall_force(&self, axis: usize, side: Side) -> [Force; 3] {
        let mut f = [0.0; 3];
        if self.grid.periodic[axis] {
            return [Force::new(0.0), Force::new(0.0), Force::new(0.0)];
        }
        let layer = match side {
            Side::Low => 0,
            Side::High => self.grid.n[axis] - 1,
        };
        let mu = self.rho * self.nu;
        let delta = 0.5 * self.grid.h[axis];
        for flat in 0..self.grid.cell_count() {
            let cell = self.grid.cell_coords(flat);
            if self.solid[flat] || cell[axis] != layer {
                continue;
            }
            let uc = self.cell_velocity(cell);
            let area = self.face_area(axis);
            for c in 0..3 {
                if c == axis {
                    continue;
                }
                let uw = self.walls.raw(axis, side.index(), c);
                f[c] += mu * (uw - uc[c].value()) / delta * area;
            }
        }
        [Force::new(f[0]), Force::new(f[1]), Force::new(f[2])]
    }

    /// Force exerted on the fluid by the solid staircase (solid neighbours of fluid cells).
    ///
    /// The discrete no-slip value sits at the centre of the solid neighbour, one full cell
    /// (h) from the fluid cell centre, so the shear uses δ = h. With this δ the wall force is the
    /// discrete viscous force of the scheme, and the steady balance with the body force is exact.
    ///
    /// Terms: PH-05-027, PH-05-028
    #[must_use]
    pub fn solid_wall_force(&self) -> [Force; 3] {
        let mut f = [0.0; 3];
        let mu = self.rho * self.nu;
        for flat in 0..self.grid.cell_count() {
            if self.solid[flat] {
                continue;
            }
            let cell = self.grid.cell_coords(flat);
            let uc = self.cell_velocity(cell);
            for axis in 0..3 {
                for sgn in [-1isize, 1] {
                    let mut q = [cell[0] as isize, cell[1] as isize, cell[2] as isize];
                    q[axis] += sgn;
                    let Some(nb) = self.wrap_cell(q) else {
                        continue;
                    };
                    if !self.solid[self.grid.cell_index(nb)] {
                        continue;
                    }
                    let delta = self.grid.h[axis];
                    let area = self.face_area(axis);
                    for c in 0..3 {
                        if c == axis {
                            continue;
                        }
                        f[c] += mu * (0.0 - uc[c].value()) / delta * area;
                    }
                }
            }
        }
        [Force::new(f[0]), Force::new(f[1]), Force::new(f[2])]
    }

    /// Max |∇·u| over fluid cells, without changing the state.
    #[must_use]
    pub fn max_divergence(&self) -> Frequency {
        let div = self.divergence(&self.u);
        let m = div
            .iter()
            .enumerate()
            .filter(|(flat, _)| !self.solid[*flat])
            .map(|(_, d)| d.abs())
            .fold(0.0, f64::max);
        Frequency::new(m)
    }

    /// Cell volume, m^3.
    fn cell_volume(&self) -> f64 {
        self.grid.h[0] * self.grid.h[1] * self.grid.h[2]
    }

    /// Area of the face normal to `axis` (product of the other spacings), m^2.
    fn face_area(&self, axis: usize) -> f64 {
        let mut a = 1.0;
        #[allow(clippy::needless_range_loop)]
        for b in 0..3 {
            if b != axis {
                a *= self.grid.h[b];
            }
        }
        a
    }

    fn wrap_cell(&self, q: [isize; 3]) -> Option<[usize; 3]> {
        self.grid.wrap_cell(q)
    }

    /// Flat index of the cell on the upper side of face `p` (the face is at the cell's lower boundary).
    fn cell_of_face(&self, p: [usize; 3]) -> usize {
        self.grid.cell_index(p)
    }

    /// Cell on the lower side of face `p` of component `c`.
    fn cell_before(&self, c: usize, p: [usize; 3]) -> usize {
        let mut q = [p[0] as isize, p[1] as isize, p[2] as isize];
        q[c] -= 1;
        let cell = self.grid.wrap_cell(q).expect("periodic or interior face");
        self.grid.cell_index(cell)
    }

    /// Face index on the upper side of `cell` along `c` (periodic wrap applied).
    fn cell_after(&self, c: usize, cell: [usize; 3]) -> [usize; 3] {
        self.face_upper(c, cell)
    }

    /// Recompute which faces are unknowns, and the diagonal of the Poisson operator.
    fn refresh_masks(&mut self) {
        for c in 0..3 {
            let dims = self.grid.dims(c);
            let mut m = vec![false; self.u[c].len()];
            for (flat, slot) in m.iter_mut().enumerate() {
                let p = decode(dims, flat);
                *slot = self.face_active(c, p);
            }
            self.active[c] = m;
        }
        self.enforce_inactive_zero();
        if self.solid.contains(&true) {
            self.spectral = None;
        }
        self.multigrid = Multigrid::build(&self.grid, &self.solid, None);
    }

    fn face_active(&self, c: usize, p: [usize; 3]) -> bool {
        let mut lo = [p[0] as isize, p[1] as isize, p[2] as isize];
        let hi = lo;
        lo[c] -= 1;
        let fluid = |q: [isize; 3]| match self.grid.wrap_cell(q) {
            Some(cc) => !self.solid[self.grid.cell_index(cc)],
            None => false,
        };
        fluid(lo) && fluid(hi)
    }

    /// Faces that are not unknowns carry no velocity (solid or impermeable wall).
    fn enforce_inactive_zero(&mut self) {
        for c in 0..3 {
            for (value, &is_active) in self.u[c].iter_mut().zip(&self.active[c]) {
                if !is_active {
                    *value = 0.0;
                }
            }
        }
    }

    /// Value of component `c` at signed face index `p`, wrapped on periodic axes.
    fn get(&self, st: &[Vec<f64>; 3], c: usize, p: [isize; 3]) -> Option<f64> {
        let d = self.grid.dims(c);
        let mut idx = [0usize; 3];
        for a in 0..3 {
            let n = d[a] as isize;
            idx[a] = if self.grid.periodic[a] {
                p[a].rem_euclid(n) as usize
            } else if (0..n).contains(&p[a]) {
                p[a] as usize
            } else {
                return None;
            };
        }
        Some(st[c][self.grid.comp_index(c, idx)])
    }

    /// Gradient of a cell field at every face of every component, zero on non-unknown faces.
    fn face_gradient(&self, field: &[f64]) -> [Vec<f64>; 3] {
        let mut out = [Vec::new(), Vec::new(), Vec::new()];
        for (c, slot_c) in out.iter_mut().enumerate() {
            let dims = self.grid.dims(c);
            let mut g = vec![0.0; self.u[c].len()];
            g.par_iter_mut().enumerate().for_each(|(flat, slot)| {
                if !self.active[c][flat] {
                    return;
                }
                let p = decode(dims, flat);
                let upper = self.cell_of_face(p);
                let lower = self.cell_before(c, p);
                *slot = (field[upper] - field[lower]) / self.grid.h[c];
            });
            *slot_c = g;
        }
        out
    }

    /// Right-hand side F(u) = −(u·∇)u + ν∇²u + g on unknown faces, 0 elsewhere.
    fn rhs(&self, st: &[Vec<f64>; 3]) -> [Vec<f64>; 3] {
        let mut out = [Vec::new(), Vec::new(), Vec::new()];
        for (c, out_c) in out.iter_mut().enumerate() {
            let dims = self.grid.dims(c);
            let mut v = vec![0.0; st[c].len()];
            // Each entry depends only on `st`, so the parallel evaluation is exact.
            v.par_iter_mut().enumerate().for_each(|(flat, slot)| {
                if !self.active[c][flat] {
                    return;
                }
                let p = decode(dims, flat);
                let pi = [p[0] as isize, p[1] as isize, p[2] as isize];
                let field = self.body_field[c].get(flat).copied().unwrap_or(0.0);
                *slot = -self.advect(st, c, pi)
                    + self.nu * self.laplacian(st, c, pi)
                    + self.body[c]
                    + field;
            });
            *out_c = v;
        }
        out
    }

    /// Conservative MAC advection ∑_a ∂(u_a u_c)/∂x_a at face `p` of component `c`.
    fn advect(&self, st: &[Vec<f64>; 3], c: usize, p: [isize; 3]) -> f64 {
        let g = &self.grid;
        let at = |k: isize| -> f64 {
            let mut q1 = p;
            q1[c] = k;
            let mut q2 = p;
            q2[c] = k + 1;
            let a = self.get(st, c, q1).expect("active face has neighbours");
            let b = self.get(st, c, q2).expect("active face has neighbours");
            0.5 * (a + b)
        };
        let cc = at(p[c]);
        let cm = at(p[c] - 1);
        let mut s = (cc * cc - cm * cm) / g.h[c];
        for a in 0..3 {
            if a == c {
                continue;
            }
            let na = g.n[a] as isize;
            let periodic = g.periodic[a];
            let flux = |qf: isize| -> f64 {
                if !periodic && (qf <= 0 || qf >= na) {
                    return 0.0;
                }
                // u_c at the corner: average of the two a-cells around face qf.
                let mut q1 = p;
                q1[a] = qf - 1;
                let mut q2 = p;
                q2[a] = qf;
                let uc = 0.5
                    * (self.get(st, c, q1).expect("corner neighbour")
                        + self.get(st, c, q2).expect("corner neighbour"));
                // u_a at the corner: average of the two c-cells around face p_c.
                let mut r1 = p;
                r1[c] = p[c] - 1;
                r1[a] = qf;
                let mut r2 = p;
                r2[a] = qf;
                let ua = 0.5
                    * (self.get(st, a, r1).expect("corner neighbour")
                        + self.get(st, a, r2).expect("corner neighbour"));
                ua * uc
            };
            let q = p[a];
            s += (flux(q + 1) - flux(q)) / g.h[a];
        }
        s
    }

    /// Laplacian of component `c` at face `p`, with no-slip ghosts on non-periodic walls.
    fn laplacian(&self, st: &[Vec<f64>; 3], c: usize, p: [isize; 3]) -> f64 {
        let g = &self.grid;
        let u0 = self.get(st, c, p).expect("active face");
        let mut s = 0.0;
        for a in 0..3 {
            let h2 = g.h[a] * g.h[a];
            let mut lo = p;
            lo[a] -= 1;
            let mut hi = p;
            hi[a] += 1;
            if a == c {
                let l = self
                    .get(st, c, lo)
                    .expect("normal neighbour of an unknown face");
                let r = self
                    .get(st, c, hi)
                    .expect("normal neighbour of an unknown face");
                s += (l + r - 2.0 * u0) / h2;
            } else {
                let l = self
                    .get(st, c, lo)
                    .unwrap_or_else(|| 2.0 * self.walls.raw(a, 0, c) - u0);
                let r = self
                    .get(st, c, hi)
                    .unwrap_or_else(|| 2.0 * self.walls.raw(a, 1, c) - u0);
                s += (l + r - 2.0 * u0) / h2;
            }
        }
        s
    }

    /// Divergence at every cell, ∑_c (u_c(upper) − u_c(lower)) / h_c.
    fn divergence(&self, st: &[Vec<f64>; 3]) -> Vec<f64> {
        let mut out = vec![0.0; self.grid.cell_count()];
        out.par_iter_mut().enumerate().for_each(|(flat, slot)| {
            let cell = self.grid.cell_coords(flat);
            let mut d = 0.0;
            for c in 0..3 {
                let lo = [cell[0] as isize, cell[1] as isize, cell[2] as isize];
                let mut hi = lo;
                hi[c] += 1;
                let a = self.get(st, c, lo).expect("lower face");
                let b = self.get(st, c, hi).expect("upper face");
                d += (b - a) / self.grid.h[c];
            }
            *slot = d;
        });
        out
    }

    /// Face index on the upper side of cell `cell` along `a`.
    fn face_upper(&self, a: usize, cell: [usize; 3]) -> [usize; 3] {
        let mut f = cell;
        f[a] += 1;
        if self.grid.periodic[a] {
            f[a] %= self.grid.n[a];
        }
        f
    }

    fn remove_fluid_mean(&self, phi: &mut [f64]) {
        let mut sum = 0.0;
        let mut count = 0usize;
        for (flat, v) in phi.iter().enumerate() {
            if !self.solid[flat] {
                sum += v;
                count += 1;
            }
        }
        if count == 0 {
            return;
        }
        let mean = sum / count as f64;
        for (flat, v) in phi.iter_mut().enumerate() {
            if !self.solid[flat] {
                *v -= mean;
            }
        }
    }

    /// Density, for typed access by callers that need ρ.
    #[must_use]
    pub fn density(&self) -> Density {
        Density::new(self.rho)
    }

    /// Kinematic viscosity, for typed access by callers that need ν.
    #[must_use]
    pub fn kinematic_viscosity(&self) -> KinematicViscosity {
        echo_core::units::Quantity::new(self.nu)
    }
}

fn decode(d: [usize; 3], flat: usize) -> [usize; 3] {
    let i = flat % d[0];
    let rest = flat / d[0];
    [i, rest % d[1], rest / d[1]]
}
