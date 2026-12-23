//! Thin cloth and sheet mechanics: membrane elasticity, discrete bending,
//! implicit time integration, contact and plastic creases.
//!
//! Terms: PH-04-062, PH-04-063, PH-04-064
//!
//! The sheet is a triangular mesh in material coordinates `(x, y)` with a
//! three-dimensional current position. The membrane energy is an orthotropic
//! St. Venant–Kirchhoff finite-element model (warp, weft and bias can have
//! different stiffnesses). Bending uses a material-coordinate quadratic
//! reconstruction of the curvature (a discrete shell); its coefficient is
//! derived directly from the plate bending rigidity `D` in N·m, with no
//! artistic factor. See `bending.rs` for the derivation and its limits.
//!
//! All internal equations are in SI units. Public entry points take the typed
//! quantities from [`echo_core::units`]; positions are `Vec3<f64>` in metres,
//! following the convention of the other echo crates.

pub mod analysis;
pub mod bending;
pub mod contact;
pub mod material;
pub mod membrane;
pub mod mesh;
pub mod plastic;
pub mod solver;

pub use analysis::{cerda_mahadevan_strained_wavelength, cerda_mahadevan_wavelength};
pub use bending::BendingOperator;
pub use contact::ContactSurface;
pub use material::{ArealDensity, BendingRigidity, LineTension, SheetMaterial};
pub use mesh::TriangularMesh;
pub use plastic::{
    PlasticHinge, elastic_springback_curvature, full_plastic_moment, moment_curvature,
    residual_crease_angle, residual_curvature, yield_moment,
};
pub use solver::{
    ClothSystem, ImplicitOptions, Integrator, MinimizeOptions, MinimizeStats, StepStats,
};

use core::fmt;

/// Errors returned by the cloth module.
///
/// Terms: PH-04-063
#[derive(Debug, Clone, PartialEq)]
pub enum ClothError {
    /// Material constants are non-physical or outside the plane-stress domain.
    InvalidMaterial(String),
    /// A mesh has invalid topology, a degenerate triangle, or too few points
    /// for the curvature stencil.
    DegenerateMesh(String),
    /// Array dimensions do not match the mesh or material.
    DimensionMismatch { expected: usize, found: usize },
    /// An implicit nonlinear solve did not converge.
    NotConverged { iterations: usize, residual: f64 },
    /// A linear solve failed (non-positive curvature or iteration limit).
    LinearSolve(String),
    /// A contact surface definition is invalid.
    InvalidContact(String),
    /// File output failed.
    Io(String),
}

impl fmt::Display for ClothError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMaterial(msg) => write!(f, "invalid sheet material: {msg}"),
            Self::DegenerateMesh(msg) => write!(f, "degenerate or unsupported mesh: {msg}"),
            Self::DimensionMismatch { expected, found } => {
                write!(f, "dimension mismatch: expected {expected}, found {found}")
            }
            Self::NotConverged {
                iterations,
                residual,
            } => write!(
                f,
                "implicit solve did not converge after {iterations} iterations (residual {residual:e})"
            ),
            Self::LinearSolve(msg) => write!(f, "linear solve failed: {msg}"),
            Self::InvalidContact(msg) => write!(f, "invalid contact surface: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for ClothError {}
