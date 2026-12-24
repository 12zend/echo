//! Melting with flow: the enthalpy method coupled with the incompressible solver through a Darcy
//! resistance in the mushy zone (Voller & Prakash 1987; Brent, Voller & Reid 1988).
//!
//! - Conserved variable: the volumetric enthalpy H (J/m³). Temperature and liquid fraction follow
//!   from H through [`PhaseLaw`] (echo-thermo), so the latent heat is included without tracking the
//!   interface.
//! - Energy: ∂H/∂t + ∇·(u φ H_l(T)) = ∇·(k(T) ∇T). The advected quantity is the liquid enthalpy
//!   weighted by the liquid fraction φ, so solid cells, which do not move, carry no enthalpy flux.
//!   The advection is MUSCL (van Leer), the diffusion central, and the time step is Heun.
//! - Momentum: Boussinesq buoyancy from T, plus the Darcy resistance in every cell
//!   K = C (1 − φ)² / (φ³ + ε) (1/s). C and ε are numerical parameters: the melting result must
//!   be insensitive to C over a range (reported in the tests). The resistance is applied implicitly
//!   by the solver, so any K ≥ 0 is stable.
//! - Walls on the non-periodic axes: Dirichlet temperature or adiabatic, with zero velocity.
//!
//! Limitations: one density for both phases (the 8–9 % volume change of melting is not modelled,
//! so the flow is driven by the buoyancy of the liquid alone); the explicit energy step needs
//! dt ≤ h² ρ c / (4 k) for the solid.
//!
//! Terms: PH-05-029, PH-05-047, PH-06-003, PH-06-005, PH-06-009, PH-06-018

use echo_core::units::{Length, Temperature, Time};

use super::energy::Wall;
use crate::incompressible::{FluidError, Grid, Solver};
use echo_thermo::enthalpy::PhaseLaw;

/// Buoyancy closure: upward acceleration (m/s²) at temperature T (K).
type Buoyancy = Box<dyn Fn(f64) -> f64>;

/// Enthalpy-form temperature transport on the cells of a grid.
///
/// Terms: PH-06-005, PH-06-009
#[derive(Clone, Debug)]
pub struct MushyEnergy {
    grid: Grid,
    law: PhaseLaw,
    h: Vec<f64>,
    walls: [[Wall; 2]; 3],
}

impl MushyEnergy {
    /// A field at the solid enthalpy of 0 K (zero), with adiabatic walls.
    ///
    /// Terms: PH-06-005
    #[must_use]
    pub fn new(grid: Grid, law: PhaseLaw) -> Self {
        let n = grid.cell_count();
        Self {
            grid,
            law,
            h: vec![0.0; n],
            walls: [[Wall::Adiabatic; 2]; 3],
        }
    }

    /// Set the wall condition on one face (`side` 0 = lower, 1 = upper) of a non-periodic axis.
    pub fn set_wall(&mut self, axis: usize, side: usize, wall: Wall) {
        self.walls[axis][side] = wall;
    }

    /// Set the initial temperature from a function of position (the enthalpy follows from the law).
    pub fn set_temperature(&mut self, f: impl Fn([Length; 3]) -> Temperature) {
        for flat in 0..self.h.len() {
            let x = self.grid.cell_centre(self.grid.cell_coords(flat));
            let t = f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])]).value();
            self.h[flat] = self.law.enthalpy(t);
        }
    }

    /// Temperature (K) of every cell, flat order.
    #[must_use]
    pub fn temperatures(&self) -> Vec<f64> {
        self.h.iter().map(|&h| self.law.state(h).0).collect()
    }

    /// Liquid fraction of every cell, flat order.
    #[must_use]
    pub fn liquid_fractions(&self) -> Vec<f64> {
        self.h.iter().map(|&h| self.law.state(h).1).collect()
    }

    /// Stored energy Σ H V (J, with V the cell volume).
    #[must_use]
    pub fn stored(&self) -> f64 {
        self.h.iter().sum::<f64>() * self.cell_volume()
    }

    /// Liquid volume Σ φ V (m³).
    #[must_use]
    pub fn liquid_volume(&self) -> f64 {
        self.liquid_fractions().iter().sum::<f64>() * self.cell_volume()
    }

    /// The phase relation.
    #[must_use]
    pub fn law(&self) -> &PhaseLaw {
        &self.law
    }

    /// The grid.
    #[must_use]
    pub fn grid(&self) -> &Grid {
        &self.grid
    }

    fn cell_volume(&self) -> f64 {
        self.grid.spacing(0).value() * self.grid.spacing(1).value() * self.grid.spacing(2).value()
    }

    fn face_area(&self, axis: usize) -> f64 {
        (0..3)
            .filter(|&b| b != axis)
            .map(|b| self.grid.spacing(b).value())
            .product()
    }

    /// Flat index of the neighbour of `flat` at offset `d` along `axis` (wrapping if periodic).
    fn neighbour(&self, flat: usize, axis: usize, d: isize) -> Option<usize> {
        let n = self.grid.cells_per_axis()[axis] as isize;
        let mut q = self.grid.cell_coords(flat).map(|v| v as isize);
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

    fn slope(centre: f64, minus: Option<f64>, plus: Option<f64>) -> f64 {
        let d1 = minus.map_or(0.0, |m| centre - m);
        let d2 = plus.map_or(0.0, |p| p - centre);
        if d1 * d2 > 0.0 {
            2.0 * d1 * d2 / (d1 + d2)
        } else {
            0.0
        }
    }

    /// Upwind MUSCL value of the advected field `q` on the face between `l` and `r`.
    fn upwind(&self, q: &[f64], u: f64, l: usize, r: usize, axis: usize) -> f64 {
        if u > 0.0 {
            let minus = self.neighbour(l, axis, -1).map(|i| q[i]);
            q[l] + 0.5 * Self::slope(q[l], minus, Some(q[r]))
        } else {
            let plus = self.neighbour(r, axis, 1).map(|i| q[i]);
            q[r] - 0.5 * Self::slope(q[r], Some(q[l]), plus)
        }
    }

    /// dH/dt and the wall heat input rate, for the face velocities `vel(component, face)`.
    fn rhs(&self, vel: &impl Fn(usize, [usize; 3]) -> f64) -> (Vec<f64>, f64) {
        let n = self.h.len();
        let temps = self.temperatures();
        let phis = self.liquid_fractions();
        let k_cell: Vec<f64> = (0..n)
            .map(|i| self.law.conductivity(temps[i], phis[i]))
            .collect();
        let q: Vec<f64> = (0..n)
            .map(|i| phis[i] * self.law.liquid_enthalpy(temps[i]))
            .collect();
        let v = self.cell_volume();
        let cells = self.grid.cells_per_axis();
        let mut out = vec![0.0; n];
        let mut q_in = 0.0;
        for axis in 0..3 {
            if cells[axis] == 1 && self.grid.is_periodic(axis) {
                continue;
            }
            let area = self.face_area(axis);
            let h = self.grid.spacing(axis).value();
            let periodic = self.grid.is_periodic(axis);
            let nfaces = if periodic {
                cells[axis]
            } else {
                cells[axis] + 1
            };
            let (b1, b2) = match axis {
                0 => (1, 2),
                1 => (0, 2),
                _ => (0, 1),
            };
            for f in 0..nfaces {
                for j in 0..cells[b1] {
                    for i in 0..cells[b2] {
                        let mut p = [0usize; 3];
                        p[axis] = f;
                        p[b1] = j;
                        p[b2] = i;
                        let hi = if f < cells[axis] {
                            Some(self.grid.cell_index(p))
                        } else if periodic {
                            let mut w = p;
                            w[axis] = 0;
                            Some(self.grid.cell_index(w))
                        } else {
                            None
                        };
                        let lo = if f > 0 {
                            let mut w = p;
                            w[axis] = f - 1;
                            Some(self.grid.cell_index(w))
                        } else if periodic {
                            let mut w = p;
                            w[axis] = cells[axis] - 1;
                            Some(self.grid.cell_index(w))
                        } else {
                            None
                        };
                        let flux = match (lo, hi) {
                            (Some(l), Some(r)) => {
                                let u = vel(axis, p);
                                let adv = if u == 0.0 {
                                    0.0
                                } else {
                                    u * self.upwind(&q, u, l, r, axis) * area
                                };
                                let k_f = 0.5 * (k_cell[l] + k_cell[r]);
                                adv - k_f * (temps[r] - temps[l]) / h * area
                            }
                            (None, Some(r)) => {
                                self.wall_flux(axis, 0, temps[r], k_cell[r], area, h)
                            }
                            (Some(l), None) => {
                                self.wall_flux(axis, 1, temps[l], k_cell[l], area, h)
                            }
                            (None, None) => 0.0,
                        };
                        if let Some(l) = lo {
                            out[l] -= flux / v;
                        }
                        if let Some(r) = hi {
                            out[r] += flux / v;
                        }
                        if lo.is_none() || hi.is_none() {
                            q_in += if hi.is_some() { flux } else { -flux };
                        }
                    }
                }
            }
        }
        (out, q_in)
    }

    fn wall_flux(&self, axis: usize, side: usize, t_in: f64, k: f64, area: f64, h: f64) -> f64 {
        match self.walls[axis][side] {
            Wall::Adiabatic => 0.0,
            Wall::Dirichlet(tw) => {
                let dtdn = if side == 0 {
                    (t_in - tw) * 2.0 / h
                } else {
                    (tw - t_in) * 2.0 / h
                };
                -k * dtdn * area
            }
        }
    }

    /// Advance by `dt` with the face velocities `vel` (Heun). Returns the wall heat input (J).
    pub fn step(&mut self, dt: f64, vel: &impl Fn(usize, [usize; 3]) -> f64) -> f64 {
        let h0 = self.h.clone();
        let (k1, q1) = self.rhs(vel);
        for ((x, a), k) in self.h.iter_mut().zip(&h0).zip(&k1) {
            *x = a + dt * k;
        }
        let (k2, q2) = self.rhs(vel);
        for (((x, a), ka), kb) in self.h.iter_mut().zip(&h0).zip(&k1).zip(&k2) {
            *x = a + 0.5 * dt * (ka + kb);
        }
        0.5 * dt * (q1 + q2)
    }
}

/// Boussinesq flow with the enthalpy-form melting: the coupled model.
///
/// Terms: PH-05-029, PH-05-047
pub struct MushyFlow {
    solver: Solver,
    energy: MushyEnergy,
    buoyancy: Buoyancy,
    /// Darcy constant C (1/s) of the mushy resistance K = C (1 − φ)² / (φ³ + ε).
    resistance_c: f64,
    /// Regularisation ε of the mushy resistance (dimensionless).
    epsilon: f64,
}

impl MushyFlow {
    /// Couple the flow solver and the melting energy on the same grid.
    ///
    /// Terms: PH-05-047
    pub fn new(
        solver: Solver,
        energy: MushyEnergy,
        buoyancy: impl Fn(f64) -> f64 + 'static,
        resistance_c: f64,
        epsilon: f64,
    ) -> Self {
        Self {
            solver,
            energy,
            buoyancy: Box::new(buoyancy),
            resistance_c,
            epsilon,
        }
    }

    /// The flow solver.
    #[must_use]
    pub fn solver(&self) -> &Solver {
        &self.solver
    }

    /// The melting energy.
    #[must_use]
    pub fn energy(&self) -> &MushyEnergy {
        &self.energy
    }

    /// Mutable access to the melting energy (for the initial state).
    pub fn energy_mut(&mut self) -> &mut MushyEnergy {
        &mut self.energy
    }

    /// Advance by `dt`. Returns the wall heat input (J).
    ///
    /// # Errors
    /// Returns [`FluidError::PressureNotConverged`] if the pressure solve fails.
    ///
    /// Terms: PH-05-047, PH-06-005
    pub fn step(&mut self, dt: Time) -> Result<f64, FluidError> {
        let dt_s = dt.value();
        let phis = self.energy.liquid_fractions();
        let temps = self.energy.temperatures();
        let c = self.resistance_c;
        let eps = self.epsilon;
        let darcy: Vec<f64> = phis
            .iter()
            .map(|&f| c * (1.0 - f).powi(2) / (f.powi(3) + eps))
            .collect();
        self.solver.set_darcy_values(&darcy);
        let body = self.buoyancy_faces(&temps);
        self.solver.set_body_values(1, body);
        self.solver.step(dt)?;
        let solver = &self.solver;
        Ok(self
            .energy
            .step(dt_s, &|c, p| solver.face_velocity(c, p).value()))
    }

    /// Buoyancy on the vertical faces (flat order) from the mean temperature of the two cells.
    fn buoyancy_faces(&self, temps: &[f64]) -> Vec<f64> {
        let grid = self.energy.grid();
        let n = grid.cells_per_axis();
        let periodic_y = grid.is_periodic(1);
        let dims = [n[0], n[1] + usize::from(!periodic_y), n[2]];
        let mut out = vec![0.0; dims[0] * dims[1] * dims[2]];
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let interior = periodic_y || (j >= 1 && j < n[1]);
                    if !interior {
                        continue;
                    }
                    let lo = grid.cell_index([i, (j + n[1] - 1) % n[1], k]);
                    let hi = grid.cell_index([i, j % n[1], k]);
                    let t_face = 0.5 * (temps[lo] + temps[hi]);
                    out[i + dims[0] * (j + dims[1] * k)] = (self.buoyancy)(t_face);
                }
            }
        }
        out
    }
}
