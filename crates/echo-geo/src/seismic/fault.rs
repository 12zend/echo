//! Strike-slip fault surface displacement from a screw dislocation, with a finite-difference
//! half-space solution for comparison.
//!
//! A vertical strike-slip fault extending infinitely along strike is the antiplane strain
//! (screw dislocation) problem. In an infinite medium a screw dislocation at `(x, z) = (0, d)`
//! with slip `b` has displacement
//! `u(x, z) = (b / 2 pi) atan2(x, d - z)` (the branch cut is the downward ray `x = 0, z > d`).
//! Adding the image at `z = -d` with the same slip enforces the free-surface condition
//! `sigma_yz = mu du/dz = 0` at `z = 0`, so the half-space displacement is
//! `u(x, z) = (b / 2 pi) [atan2(x, d - z) + atan2(x, z + d)]`
//! and on the surface `z = 0`
//!
//! `u(x, 0) = (b / pi) atan(x / d)`.
//!
//! This is the infinitely long fault / screw dislocation solution (Okada, 1985, *Bull. Seismol.
//! Soc. Am.* 75, 1135–1154 gives the general rectangular dislocation; the infinite-length screw
//! dislocation is the elementary `arctan` limit; the source text was not opened, `unverified`;
//! the formula follows directly from the harmonic potential and the image argument).
//!
//! The finite-difference solver integrates Laplace's equation `nabla^2 u = 0` in the half-plane
//! `x >= 0, z >= 0` with the fault jump at `x = 0, z > d`, the free surface `du/dz = 0` at
//! `z = 0`, and the analytic solution on the far boundaries. The odd symmetry `u(-x, z) =
//! -u(x, z)` reduces the problem to the quadrant.
//!
//! Terms: PH-13-004, PH-13-005

use std::f64::consts::PI;

use echo_core::units::Length;

use crate::seismic::SeismicError;

fn check_positive_finite(name: &str, v: f64) -> Result<(), SeismicError> {
    if !(v.is_finite() && v > 0.0) {
        return Err(SeismicError(format!("{name} must be finite and positive")));
    }
    Ok(())
}

/// Surface displacement of an infinitely long vertical strike-slip fault at depth `depth` with
/// slip `slip`: `u(x) = (b / pi) atan(x / depth)` (`x` perpendicular to strike; the far-field
/// offset between `x -> +inf` and `x -> -inf` is `b`).
///
/// Terms: PH-13-004
pub fn strike_slip_surface_displacement(
    offset: Length,
    depth: Length,
    slip: Length,
) -> Result<Length, SeismicError> {
    check_positive_finite("depth", depth.value())?;
    let x = offset.value();
    let b = slip.value();
    if !(x.is_finite() && b.is_finite()) {
        return Err(SeismicError("offset and slip must be finite".into()));
    }
    Ok(Length::new(b / PI * (x / depth.value()).atan()))
}

/// A vertical strike-slip fault of infinite strike length, top at `depth` below the surface,
/// with uniform slip `slip` (positive along strike).
///
/// Terms: PH-13-004
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StrikeSlipFault {
    /// Depth of the upper edge of the fault (m).
    /// Terms: PH-13-004
    pub depth: Length,
    /// Slip (m).
    /// Terms: PH-13-004
    pub slip: Length,
}

impl StrikeSlipFault {
    /// Creates the fault. Requires finite values and `depth > 0`.
    ///
    /// Terms: PH-13-004
    pub fn new(depth: Length, slip: Length) -> Result<Self, SeismicError> {
        check_positive_finite("depth", depth.value())?;
        if !slip.value().is_finite() {
            return Err(SeismicError("slip must be finite".into()));
        }
        Ok(Self { depth, slip })
    }

    /// Displacement in the infinite medium (no free surface), with the branch cut below the
    /// dislocation: `u = (b / 2 pi) atan2(x, depth - z)`, `z` downward.
    ///
    /// Terms: PH-13-004
    pub fn infinite_medium_displacement(
        &self,
        x: Length,
        z: Length,
    ) -> Result<Length, SeismicError> {
        if !(x.value().is_finite() && z.value().is_finite()) {
            return Err(SeismicError("coordinates must be finite".into()));
        }
        let arg = x.value().atan2(self.depth.value() - z.value());
        Ok(Length::new(self.slip.value() / (2.0 * PI) * arg))
    }

    /// Displacement in the elastic half-space `z >= 0` with a stress-free surface at `z = 0`:
    /// `u = (b / 2 pi) [atan2(x, depth - z) + atan2(x, z + depth)]`.
    ///
    /// Returns an error for `z < 0` (above the free surface) or non-finite coordinates.
    ///
    /// Terms: PH-13-004
    pub fn displacement(&self, x: Length, z: Length) -> Result<Length, SeismicError> {
        if !(x.value().is_finite() && z.value().is_finite()) {
            return Err(SeismicError("coordinates must be finite".into()));
        }
        if z.value() < 0.0 {
            return Err(SeismicError(
                "half-space displacement requires z >= 0".into(),
            ));
        }
        let d = self.depth.value();
        let zz = z.value();
        let term = x.value().atan2(d - zz) + x.value().atan2(d + zz);
        Ok(Length::new(self.slip.value() / (2.0 * PI) * term))
    }

    /// Surface displacement `u(x, 0)`.
    ///
    /// Terms: PH-13-004
    pub fn surface_displacement(&self, offset: Length) -> Result<Length, SeismicError> {
        strike_slip_surface_displacement(offset, self.depth, self.slip)
    }
}

/// Finite-difference static antiplane solution for the buried vertical strike-slip fault.
///
/// Solves `nabla^2 u = 0` on the quadrant `x in [0, extent_x]`, `z in [0, extent_z]` with
/// the fault jump on `x = 0` (`u = 0` above the fault top, `u = slip / 2` below it), the
/// stress-free surface `du/dz = 0` at `z = 0` (ghost-cell mirror), and the analytic solution
/// on `x = extent_x` and `z = extent_z`.
///
/// Terms: PH-13-004
#[derive(Clone, Debug)]
pub struct StaticFaultGrid {
    nx: usize,
    nz: usize,
    dx: f64,
    dz: f64,
    depth: f64,
    slip: f64,
    u: Vec<f64>,
}

impl StaticFaultGrid {
    /// Builds a grid with `nx x nz` nodes over `[0, extent_x] x [0, extent_z]` for a fault at
    /// `depth` with `slip`. Requires `nx >= 3`, `nz >= 3`, `0 < depth < extent_z`, positive
    /// extents and finite values.
    ///
    /// Terms: PH-13-004
    pub fn new(
        nx: usize,
        nz: usize,
        extent_x: Length,
        extent_z: Length,
        depth: Length,
        slip: Length,
    ) -> Result<Self, SeismicError> {
        if nx < 3 || nz < 3 {
            return Err(SeismicError("fault grid needs at least 3x3 nodes".into()));
        }
        check_positive_finite("extent_x", extent_x.value())?;
        check_positive_finite("extent_z", extent_z.value())?;
        check_positive_finite("depth", depth.value())?;
        if depth.value() >= extent_z.value() {
            return Err(SeismicError("depth must be less than extent_z".into()));
        }
        if !slip.value().is_finite() {
            return Err(SeismicError("slip must be finite".into()));
        }
        let dx = extent_x.value() / (nx - 1) as f64;
        let dz = extent_z.value() / (nz - 1) as f64;
        let mut grid = Self {
            nx,
            nz,
            dx,
            dz,
            depth: depth.value(),
            slip: slip.value(),
            u: vec![0.0; nx * nz],
        };
        grid.apply_boundaries();
        Ok(grid)
    }

    fn idx(&self, i: usize, j: usize) -> usize {
        i * self.nz + j
    }

    fn analytic(&self, x: f64, z: f64) -> f64 {
        let d = self.depth;
        let term = x.atan2(d - z) + x.atan2(d + z);
        self.slip / (2.0 * PI) * term
    }

    fn apply_boundaries(&mut self) {
        let nx = self.nx;
        let nz = self.nz;
        for j in 0..nz {
            let z = j as f64 * self.dz;
            let left = if z > self.depth { 0.5 * self.slip } else { 0.0 };
            let k = self.idx(0, j);
            self.u[k] = left;
            let far_x = (nx - 1) as f64 * self.dx;
            let k = self.idx(nx - 1, j);
            self.u[k] = self.analytic(far_x, z);
        }
        let far_z = (nz - 1) as f64 * self.dz;
        for i in 1..nx - 1 {
            let x = i as f64 * self.dx;
            let k = self.idx(i, nz - 1);
            self.u[k] = self.analytic(x, far_z);
        }
    }

    /// Grid size in x.
    /// Terms: PH-13-004
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Grid size in z.
    /// Terms: PH-13-004
    pub fn nz(&self) -> usize {
        self.nz
    }

    /// Grid spacing in x.
    /// Terms: PH-13-004
    pub fn dx(&self) -> Length {
        Length::new(self.dx)
    }

    /// Grid spacing in z.
    /// Terms: PH-13-004
    pub fn dz(&self) -> Length {
        Length::new(self.dz)
    }

    /// Displacement at node `(i, j)`.
    /// Terms: PH-13-004
    pub fn displacement(&self, i: usize, j: usize) -> Length {
        Length::new(self.u[self.idx(i, j)])
    }

    /// Surface displacement values `u(x_i, 0)` for all `i`.
    /// Terms: PH-13-004
    pub fn surface_displacement(&self) -> Vec<Length> {
        (0..self.nx)
            .map(|i| Length::new(self.u[self.idx(i, 0)]))
            .collect()
    }

    /// x coordinates of the grid nodes.
    /// Terms: PH-13-004
    pub fn x_coordinates(&self) -> Vec<Length> {
        (0..self.nx)
            .map(|i| Length::new(i as f64 * self.dx))
            .collect()
    }

    /// Relaxes the interior with sequential successive over-relaxation (`omega` in `(1, 2)`),
    /// stopping when the largest change in an iteration is below `tolerance * |slip|`.
    /// Returns the number of iterations performed.
    ///
    /// Terms: PH-13-004
    pub fn solve(
        &mut self,
        omega: f64,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<usize, SeismicError> {
        if !(omega.is_finite() && omega > 0.0 && omega < 2.0) {
            return Err(SeismicError("SOR omega must be in (0, 2)".into()));
        }
        if !(tolerance.is_finite() && tolerance > 0.0) {
            return Err(SeismicError("tolerance must be positive".into()));
        }
        if max_iterations == 0 {
            return Err(SeismicError("max_iterations must be positive".into()));
        }
        if self.slip == 0.0 {
            return Ok(0);
        }
        let nx = self.nx;
        let nz = self.nz;
        let inv_dx2 = 1.0 / (self.dx * self.dx);
        let inv_dz2 = 1.0 / (self.dz * self.dz);
        let denom = 2.0 * inv_dx2 + 2.0 * inv_dz2;
        let stop = tolerance * self.slip.abs();
        let mut iterations = 0;
        for iter in 1..=max_iterations {
            let mut max_change = 0.0_f64;
            // Interior rows j = 1..nz-1, columns i = 1..nx-1 (boundaries fixed).
            for j in 1..nz - 1 {
                for i in 1..nx - 1 {
                    let k = self.idx(i, j);
                    let target = ((self.u[self.idx(i - 1, j)] + self.u[self.idx(i + 1, j)])
                        * inv_dx2
                        + (self.u[self.idx(i, j - 1)] + self.u[self.idx(i, j + 1)]) * inv_dz2)
                        / denom;
                    let delta = omega * (target - self.u[k]);
                    self.u[k] += delta;
                    max_change = max_change.max(delta.abs());
                }
            }
            // Free surface row j = 0 (Neumann via ghost mirror u[i, -1] = u[i, 1]).
            let j = 0;
            let denom_s = 2.0 * inv_dx2 + 2.0 * inv_dz2;
            for i in 1..nx - 1 {
                let k = self.idx(i, j);
                let target = ((self.u[self.idx(i - 1, j)] + self.u[self.idx(i + 1, j)]) * inv_dx2
                    + 2.0 * self.u[self.idx(i, 1)] * inv_dz2)
                    / denom_s;
                let delta = omega * (target - self.u[k]);
                self.u[k] += delta;
                max_change = max_change.max(delta.abs());
            }
            iterations = iter;
            if max_change < stop {
                break;
            }
        }
        Ok(iterations)
    }
}
