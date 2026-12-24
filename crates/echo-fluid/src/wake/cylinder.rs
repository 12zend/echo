//! A circular cylinder in a periodic channel, as a Darcy resistance in the MAC solver.
//!
//! Geometry: the x axis is periodic (the wake repeats after `L_x`), the y axis has no-slip
//! walls at y = 0 and y = H, and the z axis is a unit-depth periodic direction (2-D). A
//! constant body acceleration `G` along x drives the flow. The cylinder occupies the cells
//! whose centres lie inside radius R, where the Darcy resistance is `K` (1/s) and the momentum
//! sink is ρ K u per unit volume (PH-05-047). The resistance is applied implicitly, so K may be
//! large: the flow inside the cylinder is damped to a penetration depth √(ν/K).
//!
//! Momentum budget (per unit depth). The rate of change of the total fluid momentum equals the
//! body force plus the wall force minus the drag on the cylinder:
//!
//! `dP/dt = ρ G V + F_wall,x − D`, with `D = ρ K Σ_cyl ū_x h²`.
//!
//! In steady state dP/dt = 0. [`CylinderChannel::momentum_residual`] returns
//! `dP/dt` in units of the body force, which the caller compares with the finite-difference
//! rate of change. A non-zero value in steady state means the flow is not steady.
//!
//! The drag coefficient uses the channel mean speed, so it includes blockage from the walls
//! (H/D). It is not a free-stream value; the caller must state the blockage.
//!
//! Terms: PH-05-009, PH-05-010, PH-05-011, PH-05-026, PH-05-047

use echo_core::units::{Acceleration, Density, Force, Frequency, Length, Time, Velocity};

use crate::incompressible::{FluidError, Grid, KinematicViscosity, Side, Solver};

/// Geometry and physical parameters of a cylinder channel, per unit depth.
///
/// Terms: PH-05-009, PH-05-011
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CylinderSetup {
    /// Cells along x and y.
    pub cells: [usize; 2],
    /// Cell size h, the same in x and y.
    pub spacing: Length,
    /// Cylinder diameter D = 2R.
    pub diameter: Length,
    /// Cylinder centre in the domain.
    pub centre: [Length; 2],
    /// Kinematic viscosity ν.
    pub nu: KinematicViscosity,
    /// Density ρ.
    pub rho: Density,
    /// Body acceleration along x, G.
    pub body_accel: Acceleration,
    /// Darcy resistance inside the cylinder, K.
    pub darcy_k: Frequency,
}

/// Cylinder in a periodic channel, driven by a body force.
///
/// Terms: PH-05-009, PH-05-010, PH-05-011
#[derive(Debug, Clone)]
pub struct CylinderChannel {
    setup: CylinderSetup,
    solver: Solver,
    mask: Vec<bool>,
}

impl CylinderChannel {
    /// Build the solver with the cylinder as a Darcy resistance on the cells inside R.
    ///
    /// # Errors
    /// Returns [`FluidError::InvalidGrid`] when the grid is empty or the spacing is not positive.
    ///
    /// Terms: PH-05-047, PH-05-026
    pub fn new(setup: CylinderSetup) -> Result<Self, FluidError> {
        let h = setup.spacing;
        let grid = Grid::new(
            [setup.cells[0], setup.cells[1], 1],
            [h, h, Length::new(1.0)],
            [true, false, true],
        )?;
        let mut solver = Solver::new(grid, setup.rho, setup.nu);
        solver.set_body_acceleration([
            setup.body_accel,
            Acceleration::new(0.0),
            Acceleration::new(0.0),
        ]);
        let (cx, cy) = (setup.centre[0].value(), setup.centre[1].value());
        let r2 = 0.25 * setup.diameter.value().powi(2);
        let inside = move |x: f64, y: f64| (x - cx).powi(2) + (y - cy).powi(2) < r2;
        let k = setup.darcy_k;
        solver.set_darcy_resistance(move |p: [Length; 3]| {
            if inside(p[0].value(), p[1].value()) {
                k
            } else {
                Frequency::new(0.0)
            }
        });
        let [nx, ny] = setup.cells;
        let mut mask = vec![false; nx * ny];
        for j in 0..ny {
            for i in 0..nx {
                let x = solver.grid().cell_centre([i, j, 0]);
                mask[i + nx * j] = inside(x[0], x[1]);
            }
        }
        Ok(Self {
            setup,
            solver,
            mask,
        })
    }

    /// The setup this channel was built from.
    #[must_use]
    pub fn setup(&self) -> &CylinderSetup {
        &self.setup
    }

    /// The underlying incompressible solver (read access to velocities and diagnostics).
    #[must_use]
    pub fn solver(&self) -> &Solver {
        &self.solver
    }

    /// Advance `steps` time steps of size `dt`.
    ///
    /// # Errors
    /// Returns [`FluidError::PressureNotConverged`] if the Poisson solve fails.
    pub fn advance(&mut self, dt: Time, steps: usize) -> Result<(), FluidError> {
        for _ in 0..steps {
            self.solver.step(dt)?;
        }
        Ok(())
    }

    /// Whether the cell `[i, j]` lies in the cylinder.
    #[must_use]
    pub fn in_cylinder(&self, i: usize, j: usize) -> bool {
        self.mask[i + self.setup.cells[0] * j]
    }

    /// Drag on the cylinder along x, D = ρ K Σ ū_x h² (per unit depth).
    ///
    /// Terms: PH-05-010
    #[must_use]
    pub fn drag(&self) -> Force {
        let [nx, ny] = self.setup.cells;
        let h = self.setup.spacing.value();
        let k = self.setup.darcy_k.value();
        let rho = self.setup.rho.value();
        let mut f = 0.0;
        for j in 0..ny {
            for i in 0..nx {
                if self.mask[i + nx * j] {
                    let u = self.solver.cell_velocity([i, j, 0])[0].value();
                    f += rho * k * u * h * h;
                }
            }
        }
        Force::new(f)
    }

    /// Force the two channel walls exert on the fluid along x, per unit depth.
    #[must_use]
    pub fn wall_force_x(&self) -> Force {
        Force::new(
            [Side::Low, Side::High]
                .iter()
                .map(|&s| self.solver.domain_wall_force(1, s)[0].value())
                .sum(),
        )
    }

    /// Body force on all fluid cells along x, ρ G V, per unit depth.
    #[must_use]
    pub fn body_force_x(&self) -> Force {
        let [nx, ny] = self.setup.cells;
        let h = self.setup.spacing.value();
        let area = nx as f64 * ny as f64 * h * h;
        Force::new(self.setup.rho.value() * self.setup.body_accel.value() * area)
    }

    /// Rate of change of total x-momentum, dP/dt, in units of the body force (dimensionless).
    /// It is zero in a steady state: dP/dt = ρ G V + F_wall − D.
    ///
    /// Terms: PH-05-010, PH-05-027
    #[must_use]
    pub fn momentum_residual(&self) -> f64 {
        let body = self.body_force_x().value();
        (body + self.wall_force_x().value() - self.drag().value()) / body
    }

    /// Mean x velocity over all cells: the channel mean speed Ū.
    #[must_use]
    pub fn mean_velocity(&self) -> Velocity {
        let [nx, ny] = self.setup.cells;
        let mut s = 0.0;
        for j in 0..ny {
            for i in 0..nx {
                s += self.solver.cell_velocity([i, j, 0])[0].value();
            }
        }
        Velocity::new(s / (nx * ny) as f64)
    }

    /// Reynolds number Re = Ū D / ν with the channel mean speed Ū (dimensionless).
    ///
    /// Terms: PH-05-011
    #[must_use]
    pub fn reynolds(&self) -> f64 {
        self.mean_velocity().value() * self.setup.diameter.value() / self.setup.nu.value()
    }

    /// Drag coefficient C_D = D / (½ ρ Ū² · diameter) with the channel mean speed Ū (dimensionless).
    ///
    /// Terms: PH-05-010
    #[must_use]
    pub fn drag_coefficient(&self) -> f64 {
        let u = self.mean_velocity().value();
        let rho = self.setup.rho.value();
        let d = self.setup.diameter.value();
        self.drag().value() / (0.5 * rho * u * u * d)
    }

    /// Streamwise velocity on the centreline (the two cell rows nearest y = H/2, averaged),
    /// as `(x, u)` at the cell centres, from the first cell.
    #[must_use]
    pub fn centreline_u(&self) -> Vec<(Length, Velocity)> {
        let [nx, ny] = self.setup.cells;
        let (j0, j1) = (ny / 2 - 1, ny / 2);
        (0..nx)
            .map(|i| {
                let x = self.solver.grid().cell_centre([i, 0, 0])[0];
                let u0 = self.solver.cell_velocity([i, j0, 0])[0].value();
                let u1 = self.solver.cell_velocity([i, j1, 0])[0].value();
                (Length::new(x), Velocity::new(0.5 * (u0 + u1)))
            })
            .collect()
    }

    /// Recirculation length L_r / D (dimensionless): the centreline reattachment point measured
    /// from the cylinder's rear, divided by D. `Some(0.0)` if there is no reversed flow behind it.
    ///
    /// Terms: PH-05-009, PH-05-010
    #[must_use]
    pub fn recirculation_length(&self) -> Option<f64> {
        let d = self.setup.diameter.value();
        let rear = self.setup.centre[0].value() + 0.5 * d;
        let line: Vec<(f64, f64)> = self
            .centreline_u()
            .into_iter()
            .map(|(x, u)| (x.value(), u.value()))
            .collect();
        let lx = self.setup.cells[0] as f64 * self.setup.spacing.value();
        let start = line.iter().position(|&(x, _)| x > rear)?;
        // Walk from the rear cell onward, wrapping around the periodic domain once.
        let mut prev: Option<(f64, f64)> = None;
        for &(x, u) in line[start..].iter().chain(line[..start].iter()) {
            let x_unwrapped = if x > rear { x } else { x + lx };
            if let Some((xp, up)) = prev {
                if up < 0.0 && u >= 0.0 {
                    let t = -up / (u - up);
                    let xr = xp + t * (x_unwrapped - xp);
                    return Some((xr - rear) / d);
                }
            }
            prev = Some((x_unwrapped, u));
        }
        Some(0.0)
    }
}
