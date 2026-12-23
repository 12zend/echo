//! Statistical physics and complex-systems tools on lattices.
//!
//! Covers the §19 statistical-physics section:
//!
//! - `percolation`: lattice percolation with Union–Find (PH-19-013)
//! - `critical`: 2D Ising model with the Wolff cluster algorithm and the
//!   Onsager–Yang exact solution (PH-19-014)
//! - `powerlaw`: maximum-likelihood power-law exponent estimation and Pareto
//!   sampling (PH-19-015)
//! - `selfsim`: fractional Brownian field by spectral synthesis (PH-19-016)
//! - `fractal`: diffusion-limited aggregation and box counting (PH-19-017)
//! - `stochastic`: Wiener process, Ornstein–Uhlenbeck, Euler–Maruyama and
//!   Milstein integrators (PH-19-018)
//! - `random_walk`: lattice random walks and mean-squared displacement (PH-19-019)
//! - `noise_induced`: Kramers escape rate and stochastic resonance (PH-19-020)
//! - `sandpile`: Bak–Tang–Wiesenfeld sandpile (PH-19-030)

use core::fmt;

pub mod critical;
pub mod fractal;
pub mod noise_induced;
pub mod percolation;
pub mod powerlaw;
pub mod random_walk;
pub mod sandpile;
pub mod selfsim;
pub mod stochastic;

/// Errors returned by the statistical tools.
///
/// Terms: PH-19-013, PH-19-014, PH-19-015, PH-19-016, PH-19-017, PH-19-030
#[derive(Debug, Clone, PartialEq)]
pub enum StatisticalError {
    /// A lattice dimension or sample count is zero or too small.
    InvalidSize(&'static str),
    /// A probability, exponent, coupling or temperature is outside its domain.
    OutOfRange(&'static str),
    /// Not enough data above the lower cutoff for an estimate.
    InsufficientData(&'static str),
}

impl fmt::Display for StatisticalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidSize(what) => write!(f, "invalid size: {what}"),
            Self::OutOfRange(what) => write!(f, "out of range: {what}"),
            Self::InsufficientData(what) => write!(f, "insufficient data: {what}"),
        }
    }
}

impl std::error::Error for StatisticalError {}
