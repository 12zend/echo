//! Regular grid of land elevation with base-level (outlet) nodes.
//!
//! Elevations are stored as `f64` metres internally; the public accessors return
//! [`Length`]. Node `(i, j)` has index `j * nx + i`. Outlet nodes are fixed at their
//! elevation (base level): erosion, deposition, uplift and diffusion never change them.
//!
//! Terms: PH-13-013

use echo_core::units::Length;
use std::fmt;

/// Errors of the landscape model (T-0281).
#[derive(Clone, Debug, PartialEq)]
pub enum LandscapeError {
    /// The grid has no node or a non-positive cell size.
    InvalidGrid(&'static str),
    /// A physical parameter is outside its range of validity.
    InvalidParameter(&'static str),
}

impl fmt::Display for LandscapeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGrid(what) => write!(f, "invalid grid: {what}"),
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
        }
    }
}

impl std::error::Error for LandscapeError {}

/// Elevation field on a square-cell grid with base-level (outlet) nodes.
///
/// Terms: PH-13-013
#[derive(Clone, Debug, PartialEq)]
pub struct Dem {
    nx: usize,
    ny: usize,
    cell: f64,
    z: Vec<f64>,
    outlet: Vec<bool>,
}

impl Dem {
    /// Builds a grid of `nx × ny` nodes with cell size `cell`, elevations from `f(i, j)`.
    ///
    /// # Errors
    /// Returns [`LandscapeError::InvalidGrid`] for an empty grid or a non-positive cell size.
    ///
    /// Terms: PH-13-013
    pub fn from_fn(
        nx: usize,
        ny: usize,
        cell: Length,
        mut f: impl FnMut(usize, usize) -> Length,
    ) -> Result<Self, LandscapeError> {
        if nx == 0 || ny == 0 {
            return Err(LandscapeError::InvalidGrid("no node"));
        }
        let cell = cell.value();
        if !(cell.is_finite() && cell > 0.0) {
            return Err(LandscapeError::InvalidGrid("cell size must be positive"));
        }
        let mut z = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                z.push(f(i, j).value());
            }
        }
        Ok(Self {
            nx,
            ny,
            cell,
            z,
            outlet: vec![false; nx * ny],
        })
    }

    /// Number of nodes along x.
    #[must_use]
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of nodes along y.
    #[must_use]
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Cell size (node spacing).
    ///
    /// Terms: PH-13-013
    #[must_use]
    pub fn cell(&self) -> Length {
        Length::new(self.cell)
    }

    /// Elevation of node `(i, j)`.
    ///
    /// Terms: PH-13-013
    #[must_use]
    pub fn elevation(&self, i: usize, j: usize) -> Length {
        Length::new(self.z[self.index(i, j)])
    }

    /// Marks node `(i, j)` as base level (outlet). Its elevation is then fixed.
    ///
    /// Terms: PH-13-013
    pub fn set_outlet(&mut self, i: usize, j: usize) {
        let k = self.index(i, j);
        self.outlet[k] = true;
    }

    /// Whether node `(i, j)` is a base-level outlet.
    #[must_use]
    pub fn is_outlet(&self, i: usize, j: usize) -> bool {
        self.outlet[self.index(i, j)]
    }

    /// Row-major index of node `(i, j)`.
    ///
    /// # Panics
    /// Panics if the node lies outside the grid.
    #[must_use]
    pub fn index(&self, i: usize, j: usize) -> usize {
        assert!(
            i < self.nx && j < self.ny,
            "node ({i}, {j}) outside the grid"
        );
        j * self.nx + i
    }

    /// Row-major elevations in metres (index `j * nx + i`), for the flow routing.
    #[must_use]
    pub fn heights(&self) -> &[f64] {
        &self.z
    }

    /// Row-major outlet flags (index `j * nx + i`).
    #[must_use]
    pub fn outlets(&self) -> &[bool] {
        &self.outlet
    }

    pub(crate) fn heights_mut(&mut self) -> &mut [f64] {
        &mut self.z
    }

    /// The grid transposed (`x ↔ y`). The outlet flags move with the nodes.
    ///
    /// Terms: PH-13-013
    #[must_use]
    pub fn transposed(&self) -> Self {
        self.mapped(self.ny, self.nx, |i, j| (j, i))
    }

    /// The grid rotated by 90° counter-clockwise about the grid centre.
    ///
    /// Node `(i, j)` of the result takes the value of node `(nx − 1 − j, i)` of `self`. The
    /// top-left corner `(0, 0)` moves to the bottom-left corner `(0, ny' − 1)`.
    ///
    /// Terms: PH-13-013
    #[must_use]
    pub fn rotated_90(&self) -> Self {
        let nx = self.nx;
        self.mapped(self.ny, self.nx, |i, j| (nx - 1 - j, i))
    }

    /// Builds a grid of shape `(nx, ny)` whose node `(i, j)` copies `self` at `src(i, j)`.
    fn mapped(&self, nx: usize, ny: usize, src: impl Fn(usize, usize) -> (usize, usize)) -> Self {
        let mut z = Vec::with_capacity(nx * ny);
        let mut outlet = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let (si, sj) = src(i, j);
                let k = self.index(si, sj);
                z.push(self.z[k]);
                outlet.push(self.outlet[k]);
            }
        }
        Self {
            nx,
            ny,
            cell: self.cell,
            z,
            outlet,
        }
    }
}
