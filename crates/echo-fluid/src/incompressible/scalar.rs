//! Passive scalar transport on the MAC grid: ∂φ/∂t + ∇·(u φ) = ∇·(D ∇φ).
//!
//! - Finite-volume flux form on the cells of [`Grid`]. Each face flux is the advective flux
//!   u_n φ_f (MUSCL, second order, with a selectable slope limiter) minus the diffusive flux
//!   D_f ∂φ/∂n (D_f is the mean of the two cells).
//! - Non-periodic boundaries carry no flux (walls are impermeable and insulating).
//! - Time: Heun (second order). The total ∑ φ V is conserved exactly on a closed or periodic domain.
//!
//! Terms: PH-05-025, PH-05-026

use echo_core::units::{Dimensionless, Length, Time, Velocity, Volume};

use super::{Grid, KinematicViscosity};

/// Slope limiter for the MUSCL reconstruction.
///
/// `None` is the unlimited central slope (second order, not bounded); `MinMod` and `VanLeer`
/// keep the reconstruction within the neighbouring values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Limiter {
    /// Unlimited central slope.
    None,
    /// Minmod limiter (most diffusive of the bounded choices).
    MinMod,
    /// Van Leer limiter.
    VanLeer,
}

/// Passive scalar on the cells of a grid.
///
/// Terms: PH-05-025, PH-05-026
#[derive(Debug, Clone)]
pub struct ScalarTransport {
    grid: Grid,
    phi: Vec<f64>,
    diffusivity: Vec<f64>,
    limiter: Limiter,
}

impl ScalarTransport {
    /// A scalar at zero with zero diffusivity.
    #[must_use]
    pub fn new(grid: Grid, limiter: Limiter) -> Self {
        let n = grid.cell_count();
        Self {
            grid,
            phi: vec![0.0; n],
            diffusivity: vec![0.0; n],
            limiter,
        }
    }

    /// Set φ at the cell centres from a function of position.
    pub fn set_field(&mut self, f: impl Fn([Length; 3]) -> Dimensionless) {
        for flat in 0..self.phi.len() {
            let x = self.grid.cell_centre(self.grid.cell_coords(flat));
            self.phi[flat] = f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])]).value();
        }
    }

    /// Set the diffusivity D per cell from a function of position (m²/s).
    ///
    /// Terms: PH-05-025
    pub fn set_diffusivity(&mut self, f: impl Fn([Length; 3]) -> KinematicViscosity) {
        for flat in 0..self.diffusivity.len() {
            let x = self.grid.cell_centre(self.grid.cell_coords(flat));
            self.diffusivity[flat] =
                f([Length::new(x[0]), Length::new(x[1]), Length::new(x[2])]).value();
        }
    }

    /// φ at cell `flat`.
    #[must_use]
    pub fn value(&self, cell: [usize; 3]) -> Dimensionless {
        Dimensionless::new(self.phi[self.grid.cell_index(cell)])
    }

    /// Total amount ∑ φ V over all cells.
    #[must_use]
    pub fn total(&self) -> Volume {
        let v = self.grid.spacing(0).value()
            * self.grid.spacing(1).value()
            * self.grid.spacing(2).value();
        Volume::new(self.phi.iter().sum::<f64>() * v)
    }

    /// Advance by `dt` with the face-normal velocity `velocity(axis, face)` (the face is indexed as
    /// the velocity components of [`Solver`](super::Solver) are).
    ///
    /// Terms: PH-05-025, PH-05-026
    pub fn step(&mut self, dt: Time, velocity: impl Fn(usize, [usize; 3]) -> Velocity) {
        let dt = dt.value();
        let vel: [Vec<f64>; 3] = [0, 1, 2].map(|a| {
            let dims = self.grid.dims(a);
            let mut v = vec![0.0; dims[0] * dims[1] * dims[2]];
            for (flat, slot) in v.iter_mut().enumerate() {
                *slot = velocity(a, decode(dims, flat)).value();
            }
            v
        });
        let l1 = self.tendency(&self.phi, &vel);
        let phi1: Vec<f64> = self.phi.iter().zip(&l1).map(|(p, l)| p + dt * l).collect();
        let l2 = self.tendency(&phi1, &vel);
        for (k, p) in self.phi.iter_mut().enumerate() {
            *p += 0.5 * dt * (l1[k] + l2[k]);
        }
    }

    /// dφ/dt in every cell from the face fluxes of `phi`.
    fn tendency(&self, phi: &[f64], vel: &[Vec<f64>; 3]) -> Vec<f64> {
        let fluxes: [Vec<f64>; 3] = [0, 1, 2].map(|a| self.face_fluxes(phi, vel, a));
        let mut out = vec![0.0; phi.len()];
        for (flat, slot) in out.iter_mut().enumerate() {
            let cell = self.grid.cell_coords(flat);
            let mut d = 0.0;
            for a in 0..3 {
                let lo = self.grid.dims(a);
                let lower = cell;
                let mut upper = cell;
                upper[a] += 1;
                if self.grid.is_periodic(a) {
                    upper[a] %= self.grid.cells_per_axis()[a];
                }
                let fl = fluxes[a][decode_index(lo, lower)];
                let fu = fluxes[a][decode_index(lo, upper)];
                d -= (fu - fl) / self.grid.spacing(a).value();
            }
            *slot = d;
        }
        out
    }

    /// Flux per unit face area through every face normal to `axis`.
    fn face_fluxes(&self, phi: &[f64], vel: &[Vec<f64>; 3], axis: usize) -> Vec<f64> {
        let dims = self.grid.dims(axis);
        let n = self.grid.cells_per_axis()[axis] as isize;
        let h = self.grid.spacing(axis).value();
        let mut out = vec![0.0; dims[0] * dims[1] * dims[2]];
        for (flat, slot) in out.iter_mut().enumerate() {
            let p = decode(dims, flat);
            let i = p[axis] as isize;
            if !self.grid.is_periodic(axis) && (i == 0 || i == n) {
                continue; // wall: no flux
            }
            let mut lo = [p[0] as isize, p[1] as isize, p[2] as isize];
            let hi = lo;
            lo[axis] -= 1;
            let (Some(cl), Some(cr)) = (self.cell(lo), self.cell(hi)) else {
                continue;
            };
            let u = vel[axis][flat];
            let adv = if u >= 0.0 {
                u * (phi[cl] + 0.5 * self.slope(phi, lo, axis))
            } else {
                u * (phi[cr] - 0.5 * self.slope(phi, hi, axis))
            };
            let d_face = 0.5 * (self.diffusivity[cl] + self.diffusivity[cr]);
            let diff = -d_face * (phi[cr] - phi[cl]) / h;
            *slot = adv + diff;
        }
        out
    }

    /// Flat index of the cell at signed coordinates (wrapping periodic axes), or `None` outside.
    fn cell(&self, q: [isize; 3]) -> Option<usize> {
        self.grid.wrap_cell(q).map(|c| self.grid.cell_index(c))
    }

    /// Limited slope of φ in cell `q` along `axis`; one-sided neighbours outside the domain give zero.
    fn slope(&self, phi: &[f64], q: [isize; 3], axis: usize) -> f64 {
        let value = |k: isize| {
            let mut r = q;
            r[axis] = k;
            self.cell(r).map(|i| phi[i])
        };
        let here = value(q[axis]).expect("cell in domain");
        let dl = match value(q[axis] - 1) {
            Some(v) => here - v,
            None => 0.0,
        };
        let dr = match value(q[axis] + 1) {
            Some(v) => v - here,
            None => 0.0,
        };
        match self.limiter {
            Limiter::None => 0.5 * (dl + dr),
            Limiter::MinMod => {
                if dl * dr <= 0.0 {
                    0.0
                } else {
                    dl.signum() * dl.abs().min(dr.abs())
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
}

fn decode(d: [usize; 3], flat: usize) -> [usize; 3] {
    let i = flat % d[0];
    let rest = flat / d[0];
    [i, rest % d[1], rest / d[1]]
}

fn decode_index(d: [usize; 3], p: [usize; 3]) -> usize {
    p[0] + d[0] * (p[1] + d[1] * p[2])
}
