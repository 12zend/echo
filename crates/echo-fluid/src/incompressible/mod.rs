//! 非圧縮・等温の流れの基準実装（MAC 格子、射影法）。
//!
//! 離散化は `docs/adr/ADR-0006-thermofluid-reference.md` §3・§5 に従う。
//! - 食い違い（MAC）格子。速度成分は、その成分の法線方向の面に置く。
//! - 移流は 2 次の保存形、粘性は陽的（Heun 法の中で評価）。
//! - 時間は Heun（2 次）の予測子の後に射影する。圧力は射影のポアソン方程式を
//!   前処理つき共役勾配法で解く。
//! - 固体セルは速度 0（階段状の境界）。周期境界と壁（壁の接線速度つき）を軸ごとに選ぶ。
//!
//! 内部の数値配列は SI 単位の `f64` である（添字の並びは [`Grid`] が決める）。
//! 物理量の入出力は `echo_core::units` の型で受け渡す。
//!
//! Terms: PH-05-001, PH-05-002, PH-05-013, PH-05-026, PH-05-027

use std::fmt;

use echo_core::units::{Dim, Quantity};
use typenum::consts::{N1, P2, Z0};

pub(crate) mod cg;
mod grid;
mod multigrid;
mod periodic;
mod pressure;
mod scalar;
mod solver;
mod spectral;

pub use grid::Grid;
pub use periodic::PeriodicFlow;
pub use scalar::{Limiter, ScalarTransport};
pub use solver::{Side, Solver, StepReport, Walls};

/// Kinematic viscosity ν = μ / ρ, L^2 T^-1 (m^2/s).
///
/// Terms: PH-05-027
pub type KinematicViscosity<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Errors returned by the incompressible solver.
///
/// Terms: PH-05-013
#[derive(Debug, Clone, PartialEq)]
pub enum FluidError {
    /// The grid has an axis with zero cells, or a non-positive spacing.
    InvalidGrid(String),
    /// The solid mask does not match the number of cells.
    InvalidSolidMask {
        /// Number of cells expected by the grid.
        expected: usize,
        /// Number of entries actually supplied.
        actual: usize,
    },
    /// The pressure Poisson solve did not reach the requested residual.
    PressureNotConverged {
        /// Iterations performed.
        iterations: usize,
        /// Relative residual reached.
        relative_residual: f64,
    },
}

impl fmt::Display for FluidError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGrid(msg) => write!(f, "invalid grid: {msg}"),
            Self::InvalidSolidMask { expected, actual } => {
                write!(f, "solid mask has {actual} entries, expected {expected}")
            }
            Self::PressureNotConverged {
                iterations,
                relative_residual,
            } => write!(
                f,
                "pressure solve did not converge after {iterations} iterations (relative residual {relative_residual:e})"
            ),
        }
    }
}

impl std::error::Error for FluidError {}
