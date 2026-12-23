//! Buoyancy-driven flow (natural convection) by coupling the incompressible solver with the
//! temperature transport, in the Boussinesq approximation.
//!
//! The density changes enter only the buoyancy term. The body acceleration on each vertical face is
//! a(T) = −g (ρ(T) − ρ0)/ρ0, evaluated at the face temperature (mean of the two cells), with the
//! sign of the upward direction. The closure `buoyancy` returns a(T) in m/s² for a temperature T
//! in kelvin. The hydrostatic part is absorbed by the pressure.
//!
//! Each step: buoyancy from the current T, one projection step of the flow, then one transport
//! step of T with the new face velocities. The coupling is first order in time (the velocity is
//! lagged by a half step); the spatial scheme is second order.
//!
//! Terms: PH-05-029, PH-05-030, PH-06-003

use echo_core::units::Time;

use super::energy::Energy;
use crate::incompressible::{FluidError, Solver};

/// Buoyancy closure: upward acceleration (m/s²) of a fluid element at temperature T (K).
type Buoyancy = Box<dyn Fn(f64) -> f64>;

/// Boussinesq natural convection: flow, temperature and buoyancy closure.
///
/// Terms: PH-05-029, PH-05-030
pub struct Boussinesq {
    solver: Solver,
    energy: Energy,
    buoyancy: Buoyancy,
}

impl Boussinesq {
    /// Couple a flow solver and a temperature field on the same grid. Gravity acts along the
    /// second axis (`y`), and `buoyancy(T)` gives the upward acceleration of a fluid at T.
    ///
    /// Terms: PH-05-029
    pub fn new(solver: Solver, energy: Energy, buoyancy: impl Fn(f64) -> f64 + 'static) -> Self {
        Self {
            solver,
            energy,
            buoyancy: Box::new(buoyancy),
        }
    }

    /// The flow solver.
    #[must_use]
    pub fn solver(&self) -> &Solver {
        &self.solver
    }

    /// The temperature field.
    #[must_use]
    pub fn energy(&self) -> &Energy {
        &self.energy
    }

    /// Mutable access to the temperature field (to set the initial state).
    pub fn energy_mut(&mut self) -> &mut Energy {
        &mut self.energy
    }

    /// Advance by `dt`. Returns the heat that entered through the walls (K m³).
    ///
    /// # Errors
    /// Returns [`FluidError::PressureNotConverged`] if the pressure solve fails.
    ///
    /// Terms: PH-05-029, PH-06-003
    pub fn step(&mut self, dt: Time) -> Result<f64, FluidError> {
        let dt_s = dt.value();
        let body = self.buoyancy_faces();
        self.solver.set_body_values(1, body);
        self.solver.step(dt)?;
        let solver = &self.solver;
        Ok(self
            .energy
            .step(dt_s, &|c, p| solver.face_velocity(c, p).value()))
    }

    /// Buoyancy acceleration on every face of the vertical component (flat order), from the mean
    /// temperature of the two cells across each interior face. Other faces get 0.
    fn buoyancy_faces(&self) -> Vec<f64> {
        let grid = self.solver.grid();
        let n = grid.cells_per_axis();
        let periodic_y = grid.is_periodic(1);
        // Dimensions of component 1: one extra face along y on a non-periodic axis.
        let dims = [n[0], n[1] + usize::from(!periodic_y), n[2]];
        let mut out = vec![0.0; dims[0] * dims[1] * dims[2]];
        for k in 0..dims[2] {
            for j in 0..dims[1] {
                for i in 0..dims[0] {
                    let interior = periodic_y || (j >= 1 && j < n[1]);
                    if !interior {
                        continue;
                    }
                    let lo = [i, (j + n[1] - 1) % n[1], k];
                    let hi = [i, j % n[1], k];
                    let t_face = 0.5
                        * (self.energy.temperature(lo).value()
                            + self.energy.temperature(hi).value());
                    out[i + dims[0] * (j + dims[1] * k)] = (self.buoyancy)(t_face);
                }
            }
        }
        out
    }

    /// Mean Nusselt number on one wall of a non-periodic axis, with the wall at temperature
    /// `t_wall` and the reference temperature difference `delta_t` over length `length`:
    /// Nu = (1/N) Σ_cells (dT/dn)_wall · length / delta_t, with the wall gradient over the half cell.
    ///
    /// Terms: PH-06-003
    #[must_use]
    pub fn wall_nusselt(
        &self,
        axis: usize,
        side: usize,
        t_wall: f64,
        delta_t: f64,
        length: f64,
    ) -> f64 {
        let grid = self.energy.grid();
        let n = grid.cells_per_axis();
        let h = grid.spacing(axis).value();
        let (b1, b2) = match axis {
            0 => (1, 2),
            1 => (0, 2),
            _ => (0, 1),
        };
        let mut sum = 0.0;
        let mut count = 0usize;
        for q in 0..n[b1] {
            for r in 0..n[b2] {
                let mut p = [0usize; 3];
                p[b1] = q;
                p[b2] = r;
                p[axis] = if side == 0 { 0 } else { n[axis] - 1 };
                let t_in = self.energy.temperature(p).value();
                let dtdn = if side == 0 {
                    (t_in - t_wall) * 2.0 / h
                } else {
                    (t_wall - t_in) * 2.0 / h
                };
                // Heat leaving the wall into the fluid, made dimensionless.
                sum += -dtdn * length / delta_t;
                count += 1;
            }
        }
        sum / count as f64
    }
}
