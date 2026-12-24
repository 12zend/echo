//! Two-component reaction–diffusion on a periodic 2-D grid.
//!
//! The diffusion part is implicit (Peaceman–Rachford ADI, second order in time), the
//! reaction part is an explicit RK4 on each cell, and the two are combined by Strang
//! splitting. Linear stability (growth rate of Fourier modes) is in [`linear`].
//!
//! Terms: PH-19-006, PH-19-007, PH-19-031, PH-11-030, PH-11-032

use echo_core::units::{Dim, Length, Quantity};
use typenum::consts::{N1, P2, Z0};

mod cyclic;
mod diffusion;
mod kinetics;
pub mod linear;
pub mod oregonator;
mod system;

pub use diffusion::diffuse;
pub use kinetics::{Barkley, GrayScott, Kinetics, Schnakenberg};
pub use oregonator::Oregonator;
pub use system::ReactionDiffusion;

/// Diffusivity, L^2 T^-1 (m^2 s^-1). Dimensionless models pass a number in their own units.
///
/// Terms: PH-11-030
pub type Diffusivity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Error returned when a grid cannot carry a periodic stencil.
///
/// Terms: PH-19-006
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GridError {
    /// A periodic direction needs at least three points for distinct neighbours.
    TooFewPoints,
    /// The spacing must be positive and finite.
    BadSpacing,
}

impl std::fmt::Display for GridError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            GridError::TooFewPoints => write!(f, "a periodic direction needs at least 3 points"),
            GridError::BadSpacing => write!(f, "grid spacing must be positive and finite"),
        }
    }
}

impl std::error::Error for GridError {}

/// A uniform square periodic grid with `nx` by `ny` cells.
///
/// Terms: PH-19-006
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Grid {
    nx: usize,
    ny: usize,
    h: f64,
}

impl Grid {
    /// Creates a periodic grid with spacing `h` in both directions.
    ///
    /// Terms: PH-19-006
    pub fn new(nx: usize, ny: usize, h: Length) -> Result<Self, GridError> {
        if nx < 3 || ny < 3 {
            return Err(GridError::TooFewPoints);
        }
        let h = h.value();
        if !(h.is_finite() && h > 0.0) {
            return Err(GridError::BadSpacing);
        }
        Ok(Self { nx, ny, h })
    }

    /// Number of cells along x.
    ///
    /// Terms: PH-19-006
    pub fn nx(&self) -> usize {
        self.nx
    }

    /// Number of cells along y.
    ///
    /// Terms: PH-19-006
    pub fn ny(&self) -> usize {
        self.ny
    }

    /// Grid spacing in metres.
    ///
    /// Terms: PH-19-006
    pub fn spacing(&self) -> Length {
        Length::new(self.h)
    }
}

/// A scalar field on a [`Grid`], stored row by row (index `i + nx * j`).
///
/// Terms: PH-19-006
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    grid: Grid,
    data: Vec<f64>,
}

impl Field {
    /// A field of zeros.
    ///
    /// Terms: PH-19-006
    pub fn zeros(grid: Grid) -> Self {
        Self {
            grid,
            data: vec![0.0; grid.nx * grid.ny],
        }
    }

    /// A field from a closure `f(i, j)`.
    ///
    /// Terms: PH-19-006
    pub fn from_fn(grid: Grid, mut f: impl FnMut(usize, usize) -> f64) -> Self {
        let mut out = Self::zeros(grid);
        for j in 0..grid.ny {
            for i in 0..grid.nx {
                out.data[i + grid.nx * j] = f(i, j);
            }
        }
        out
    }

    /// The grid this field lives on.
    ///
    /// Terms: PH-19-006
    pub fn grid(&self) -> Grid {
        self.grid
    }

    /// Value at cell `(i, j)`.
    ///
    /// Terms: PH-19-006
    pub fn get(&self, i: usize, j: usize) -> f64 {
        self.data[i + self.grid.nx * j]
    }

    /// Sets the value at cell `(i, j)`.
    ///
    /// Terms: PH-19-006
    pub fn set(&mut self, i: usize, j: usize, value: f64) {
        self.data[i + self.grid.nx * j] = value;
    }

    /// Sum over all cells (proportional to the total amount on the grid).
    ///
    /// Terms: PH-11-030
    pub fn total(&self) -> f64 {
        self.data.iter().sum()
    }

    /// Largest absolute difference from another field on the same grid.
    ///
    /// Terms: PH-19-006
    pub fn max_abs_difference(&self, other: &Field) -> f64 {
        self.data
            .iter()
            .zip(&other.data)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0, f64::max)
    }

    pub(crate) fn raw(&self) -> &[f64] {
        &self.data
    }

    pub(crate) fn raw_mut(&mut self) -> &mut [f64] {
        &mut self.data
    }
}
