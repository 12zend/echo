//! Temperature transport on the cells of a [`Grid`]: ∂T/∂t + ∇·(u T) = ∇·(α ∇T).
//!
//! - Finite-volume flux form. Each face carries the advective flux u_n T_f A (MUSCL with the van
//!   Leer limiter, second order in space) and the diffusive flux −α (∂T/∂n) A (central).
//! - Walls on the non-periodic axes are [`Wall::Adiabatic`] (no flux) or [`Wall::Dirichlet`]
//!   (fixed temperature, the gradient is taken over the half cell). The velocity is taken as zero
//!   at walls, which the incompressible solver guarantees.
//! - Time: Heun (second order) with the velocity held fixed during a step.
//! - The stored energy Σ T V changes only by the wall heat input. The flux form makes the interior
//!   faces cancel exactly, so the balance closes to round-off for any velocity field.
//!
//! Units: T is in kelvin, α in m²/s, and the stored quantity is T V (per unit ρ c_p, K m³).
//!
//! Terms: PH-05-025, PH-05-029, PH-06-003

use echo_core::units::{Length, Temperature};

use crate::incompressible::{Grid, KinematicViscosity};

/// Thermal boundary condition on one face of a non-periodic axis.
///
/// Terms: PH-06-003
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Wall {
    /// No heat flux through the wall.
    Adiabatic,
    /// Fixed wall temperature (kelvin).
    Dirichlet(f64),
}

/// Temperature field on the cells of a grid with its diffusivity and walls.
///
/// Terms: PH-05-025, PH-06-003
#[derive(Debug, Clone)]
pub struct Energy {
    grid: Grid,
    t: Vec<f64>,
    alpha: f64,
    /// `walls[axis][0]` is the lower face, `walls[axis][1]` the upper face.
    walls: [[Wall; 2]; 3],
}

impl Energy {
    /// A field at 0 K with thermal diffusivity `alpha` and adiabatic walls.
    ///
    /// Terms: PH-06-003
    #[must_use]
    pub fn new(grid: Grid, alpha: KinematicViscosity) -> Self {
        let n = grid.cell_count();
        Self {
            grid,
            t: vec![0.0; n],
            alpha: alpha.value(),
            walls: [[Wall::Adiabatic; 2]; 3],
        }
    }

    /// Set the wall condition on one face (`side` 0 = lower, 1 = upper) of a non-periodic axis.
    ///
    /// Terms: PH-06-003
    pub fn set_wall(&mut self, axis: usize, side: usize, wall: Wall) {
        self.walls[axis][side] = wall;
    }

    /// Set T at the cell centres from a function of position.
    pub fn set_field(&mut self, f: impl Fn([Length; 3]) -> Temperature) {
        for flat in 0..self.t.len() {
            let x = self.grid.cell_centre(self.grid.cell_coords(flat));
            self.t[flat] = f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])]).value();
        }
    }

    /// Temperature of a cell.
    #[must_use]
    pub fn temperature(&self, cell: [usize; 3]) -> Temperature {
        Temperature::new(self.t[self.grid.cell_index(cell)])
    }

    /// Raw cell values in flat order (`Grid::cell_index`).
    #[must_use]
    pub fn values(&self) -> &[f64] {
        &self.t
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    /// Stored energy Σ T V (K m³ with ρ c_p = 1).
    #[must_use]
    pub fn stored(&self) -> f64 {
        let v = self.cell_volume();
        self.t.iter().sum::<f64>() * v
    }

    fn cell_volume(&self) -> f64 {
        self.grid.spacing(0).value() * self.grid.spacing(1).value() * self.grid.spacing(2).value()
    }

    /// Face area perpendicular to `axis`.
    fn face_area(&self, axis: usize) -> f64 {
        (0..3)
            .filter(|&b| b != axis)
            .map(|b| self.grid.spacing(b).value())
            .product()
    }

    /// Cell index along `axis` at signed offset `d` from `p`, wrapping on periodic axes. `None`
    /// outside a non-periodic domain.
    fn neighbour(&self, p: [usize; 3], axis: usize, d: isize) -> Option<usize> {
        let n = self.grid.cells_per_axis()[axis] as isize;
        let mut q = [p[0] as isize, p[1] as isize, p[2] as isize];
        let v = q[axis] + d;
        q[axis] = if self.grid.is_periodic(axis) {
            v.rem_euclid(n)
        } else if (0..n).contains(&v) {
            v
        } else {
            return None;
        };
        Some(
            self.grid
                .cell_index([q[0] as usize, q[1] as usize, q[2] as usize]),
        )
    }

    /// Van Leer slope of a cell from its two one-sided differences; a missing neighbour gives 0.
    fn slope(&self, centre: f64, minus: Option<f64>, plus: Option<f64>) -> f64 {
        let d1 = minus.map_or(0.0, |m| centre - m);
        let d2 = plus.map_or(0.0, |p| p - centre);
        if d1 * d2 > 0.0 {
            2.0 * d1 * d2 / (d1 + d2)
        } else {
            0.0
        }
    }

    /// Right-hand side dT/dt and the wall heat input rate (K m³ per second, ρ c_p = 1).
    ///
    /// `vel(c, p)` is the normal velocity of face `p` of component `c` (faces in
    /// `Solver::face_velocity` order).
    fn rhs(&self, vel: &impl Fn(usize, [usize; 3]) -> f64) -> (Vec<f64>, f64) {
        let mut k = vec![0.0; self.t.len()];
        let mut q_in = 0.0;
        let v = self.cell_volume();
        let n = self.grid.cells_per_axis();
        for axis in 0..3 {
            if n[axis] == 1 && self.grid.is_periodic(axis) {
                // A single periodic cell has no neighbour along this axis.
                continue;
            }
            let area = self.face_area(axis);
            let h = self.grid.spacing(axis).value();
            let periodic = self.grid.is_periodic(axis);
            let nfaces = if periodic { n[axis] } else { n[axis] + 1 };
            let (b1, b2) = match axis {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            for f in 0..nfaces {
                for j in 0..n[b1] {
                    for i in 0..n[b2] {
                        let mut p = [0usize; 3];
                        p[axis] = f;
                        p[b1] = j;
                        p[b2] = i;
                        // Cells on either side of face f along `axis`.
                        let hi = if f < n[axis] {
                            Some(self.grid.cell_index(p))
                        } else if periodic {
                            Some(self.grid.cell_index(self.with_axis(p, axis, 0)))
                        } else {
                            None
                        };
                        let lo = if f > 0 {
                            Some(self.grid.cell_index(self.with_axis(p, axis, f - 1)))
                        } else if periodic {
                            Some(self.grid.cell_index(self.with_axis(p, axis, n[axis] - 1)))
                        } else {
                            None
                        };
                        let flux = match (lo, hi) {
                            (Some(l), Some(r)) => {
                                let u = vel(axis, p);
                                let tl = self.t[l];
                                let tr = self.t[r];
                                let adv = if u == 0.0 {
                                    0.0
                                } else {
                                    u * self.upwind_face(u, l, r, axis) * area
                                };
                                adv - self.alpha * (tr - tl) / h * area
                            }
                            (None, Some(r)) => {
                                // Lower wall: the face is the lower boundary of cell r.
                                self.wall_flux(axis, 0, self.t[r], area, h)
                            }
                            (Some(l), None) => {
                                // Upper wall: the face is the upper boundary of cell l.
                                self.wall_flux(axis, 1, self.t[l], area, h)
                            }
                            (None, None) => 0.0,
                        };
                        if let Some(l) = lo {
                            k[l] -= flux / v;
                        }
                        if let Some(r) = hi {
                            k[r] += flux / v;
                        }
                        if lo.is_none() || hi.is_none() {
                            // Flux in +axis is into the domain at the lower wall, out at the upper.
                            q_in += if hi.is_some() { flux } else { -flux };
                        }
                    }
                }
            }
        }
        (k, q_in)
    }

    fn with_axis(&self, mut p: [usize; 3], axis: usize, value: usize) -> [usize; 3] {
        p[axis] = value;
        p
    }

    /// Upwind MUSCL (van Leer) face value of T between cells `l` and `r` (flat indices) of the
    /// face whose cell coordinates are `p` along `axis`. Ghost values on a non-periodic edge are
    /// replaced by the cell itself (zero slope).
    fn upwind_face(&self, u: f64, l: usize, r: usize, axis: usize) -> f64 {
        if u > 0.0 {
            let up = self.t[l];
            let minus = self.neighbour_flat(l, axis, -1).map(|i| self.t[i]);
            up + 0.5 * self.slope(up, minus, Some(self.t[r]))
        } else {
            let dn = self.t[r];
            let plus = self.neighbour_flat(r, axis, 1).map(|i| self.t[i]);
            dn - 0.5 * self.slope(dn, Some(self.t[l]), plus)
        }
    }

    fn neighbour_flat(&self, flat: usize, axis: usize, d: isize) -> Option<usize> {
        self.neighbour(self.grid.cell_coords(flat), axis, d)
    }

    /// Diffusive wall flux in +axis through a Dirichlet wall (zero for an adiabatic one).
    /// `side` 0 is the lower wall (the inside cell lies above it), 1 the upper wall. The gradient is
    /// taken over the half cell between the wall and the cell centre.
    fn wall_flux(&self, axis: usize, side: usize, t_in: f64, area: f64, h: f64) -> f64 {
        match self.walls[axis][side] {
            Wall::Adiabatic => 0.0,
            Wall::Dirichlet(tw) => {
                let dtdn = if side == 0 {
                    (t_in - tw) * 2.0 / h
                } else {
                    (tw - t_in) * 2.0 / h
                };
                // dT/dx = dtdn at both walls, since x increases into the domain at the lower one.
                -self.alpha * dtdn * area
            }
        }
    }

    /// Advance by `dt` with the face velocities `vel` (Heun). Returns the heat that entered
    /// through the walls during the step (K m³ with ρ c_p = 1).
    ///
    /// Terms: PH-05-025, PH-06-003
    pub fn step(&mut self, dt: f64, vel: &impl Fn(usize, [usize; 3]) -> f64) -> f64 {
        let t0 = self.t.clone();
        let (k1, q1) = self.rhs(vel);
        for ((x, a), k) in self.t.iter_mut().zip(&t0).zip(&k1) {
            *x = a + dt * k;
        }
        let (k2, q2) = self.rhs(vel);
        for (((x, a), ka), kb) in self.t.iter_mut().zip(&t0).zip(&k1).zip(&k2) {
            *x = a + 0.5 * dt * (ka + kb);
        }
        0.5 * dt * (q1 + q2)
    }
}
