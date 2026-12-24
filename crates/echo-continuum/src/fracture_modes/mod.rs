//! Fracture modes: ductile fracture, shear localisation, environmental cracking,
//! thermal shock and thermal fatigue, cleavage and fragmentation, puncture and
//! orthogonal cutting, tearing and delamination.
//!
//! The models here are the textbook-level (T1/T2) phenomenological descriptions of
//! `cards/s04/PH-04-009`, `PH-04-031`, `PH-04-045`, `PH-04-046`, `PH-04-047`,
//! `PH-04-048`, `PH-04-049`, `PH-04-050`, `PH-04-051`, `PH-04-052`, `PH-04-053`
//! and `PH-04-069`. Material values are passed in by the caller (or the lab);
//! no hidden material constants are stored in the models.
//!
//! Terms: PH-04-009 PH-04-031 PH-04-045 PH-04-046 PH-04-047 PH-04-048
//! Terms: PH-04-049 PH-04-050 PH-04-051 PH-04-052 PH-04-053 PH-04-069

pub mod ductile;
pub mod environmental;
pub mod fragmentation;
pub mod interfaces;
pub mod machining;
pub mod thermal;

use std::fmt;

/// Errors returned by the fracture-mode models.
///
/// Terms: PH-04-009
#[derive(Debug, Clone, PartialEq)]
pub enum FractureError {
    /// A parameter is outside its physical domain.
    InvalidParameter(&'static str),
    /// The input lies outside the validity range of the model.
    OutOfRange(&'static str),
    /// An iterative or numerical solver did not converge.
    NoConvergence(&'static str),
}

impl fmt::Display for FractureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::OutOfRange(what) => write!(f, "outside the validity range: {what}"),
            Self::NoConvergence(what) => write!(f, "no convergence: {what}"),
        }
    }
}

impl std::error::Error for FractureError {}

/// Result type of the fracture-mode models.
///
/// Terms: PH-04-009
pub type Result<T> = std::result::Result<T, FractureError>;

/// Fracture energy per unit crack area in J/m² (= N/m).
///
/// `echo-core::units` has no alias for J m⁻², so this newtype fixes the unit.
/// It is used for surface energy γ_s, critical energy release rate G_c and the
/// energy release rate G of cracks and interfaces.
///
/// Terms: PH-04-049 PH-04-051 PH-04-069
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct FractureEnergy(f64);

impl FractureEnergy {
    /// Creates a fracture energy from a value in J/m² (must be finite and non-negative).
    ///
    /// Terms: PH-04-049
    pub fn new(j_per_m2: f64) -> Result<Self> {
        if j_per_m2.is_finite() && j_per_m2 >= 0.0 {
            Ok(Self(j_per_m2))
        } else {
            Err(FractureError::InvalidParameter(
                "fracture energy must be finite and non-negative",
            ))
        }
    }

    /// Value in J/m².
    ///
    /// Terms: PH-04-049
    pub fn value(self) -> f64 {
        self.0
    }
}
