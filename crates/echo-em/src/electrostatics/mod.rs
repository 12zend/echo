//! Electrostatics, charging, dielectrics, discharges, electromechanical coupling and crosstalk.
//!
//! This module holds the models of T-0349:
//!
//! - [`field`]: Coulomb's law, superposition, Gauss's law, charge quantization and leakage
//!   (PH-07-001, PH-07-002, PH-07-011);
//! - [`dielectric`]: linear dielectric slab, polarization and bound charge (PH-07-003);
//! - [`discharge`]: breakdown criterion, Paschen's law and the RC discharge (PH-07-005);
//! - [`tribo`]: contact charging, charge conservation and separation voltage (PH-07-047);
//! - [`transducer`]: linear piezoelectricity, pyroelectricity and electrostriction
//!   (PH-07-043, PH-07-044, PH-07-045);
//! - [`crosstalk`]: coupled lossless transmission lines (PH-07-068).
//!
//! Constants come from [`crate::plasma::constants`] (CODATA 2022 / SI 2019).
//!
//! Terms: PH-07-001, PH-07-002, PH-07-003, PH-07-005, PH-07-011, PH-07-043, PH-07-044,
//! PH-07-045, PH-07-047, PH-07-068

use core::fmt;

use echo_core::units::{Dim, Dimensionless, Quantity};
use typenum::consts::{N1, N2, N3, P1, P2, P3, P4, P6, Z0};

pub mod crosstalk;
pub mod dielectric;
pub mod discharge;
pub mod field;
pub mod transducer;
pub mod tribo;

/// Voltage, `L² M T⁻³ I⁻¹` (V).
///
/// Terms: PH-07-005, PH-07-011, PH-07-047
pub type Voltage<T = f64> = Quantity<Dim<P2, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Electric field strength, `L M T⁻³ I⁻¹` (V m⁻¹).
///
/// Terms: PH-07-001, PH-07-011
pub type ElectricField<T = f64> = Quantity<Dim<P1, P1, N3, N1, Z0, Z0, Z0>, T>;

/// Capacitance, `L⁻² M⁻¹ T⁴ I²` (F).
///
/// Terms: PH-07-005, PH-07-003
pub type Capacitance<T = f64> = Quantity<Dim<N2, N1, P4, P2, Z0, Z0, Z0>, T>;

/// Resistance, `L² M T⁻³ I⁻²` (Ω).
///
/// Terms: PH-07-005
pub type Resistance<T = f64> = Quantity<Dim<P2, P1, N3, N2, Z0, Z0, Z0>, T>;

/// Surface charge density, `L⁻² T I` (C m⁻²).
///
/// Terms: PH-07-002, PH-07-003, PH-07-047
pub type SurfaceChargeDensity<T = f64> = Quantity<Dim<N2, Z0, P1, P1, Z0, Z0, Z0>, T>;

/// Polarization, `L⁻² T I` (C m⁻²).
///
/// Terms: PH-07-003, PH-07-043, PH-07-045
pub type Polarization<T = f64> = SurfaceChargeDensity<T>;

/// Electric flux density, `L⁻² T I` (C m⁻²).
///
/// Terms: PH-07-003, PH-07-043
pub type ElectricFluxDensity<T = f64> = SurfaceChargeDensity<T>;

/// Permittivity, `L⁻³ M⁻¹ T⁴ I²` (F m⁻¹).
///
/// Terms: PH-07-003, PH-07-043
pub type Permittivity<T = f64> = Quantity<Dim<N3, N1, P4, P2, Z0, Z0, Z0>, T>;

/// Electrical conductivity, `L⁻³ M⁻¹ T³ I²` (S m⁻¹).
///
/// Terms: PH-07-002
pub type Conductivity<T = f64> = Quantity<Dim<N3, N1, P3, P2, Z0, Z0, Z0>, T>;

/// Piezoelectric coefficient, `L⁻¹ M⁻¹ T³ I` (C N⁻¹ = m V⁻¹).
///
/// Terms: PH-07-043
pub type PiezoelectricCoefficient<T = f64> = Quantity<Dim<N1, N1, P3, P1, Z0, Z0, Z0>, T>;

/// Elastic compliance, `L M⁻¹ T²` (m² N⁻¹).
///
/// Terms: PH-07-043
pub type ElasticCompliance<T = f64> = Quantity<Dim<P1, N1, P2, Z0, Z0, Z0, Z0>, T>;

/// Electrostriction coefficient, `L⁻² M⁻² T⁶ I²` (m² V⁻²).
///
/// Terms: PH-07-045
pub type ElectrostrictionCoefficient<T = f64> = Quantity<Dim<N2, N2, P6, P2, Z0, Z0, Z0>, T>;

/// Pyroelectric coefficient, `L⁻² T I Θ⁻¹` (C m⁻² K⁻¹).
///
/// Terms: PH-07-044
pub type PyroelectricCoefficient<T = f64> = Quantity<Dim<N2, Z0, P1, P1, N1, Z0, Z0>, T>;

/// Rate of temperature change, `Θ T⁻¹` (K s⁻¹).
///
/// Terms: PH-07-044
pub type TemperatureRate<T = f64> = Quantity<Dim<Z0, Z0, N1, Z0, P1, Z0, Z0>, T>;

/// Inductance per unit length, `L M T⁻² I⁻²` (H m⁻¹).
///
/// Terms: PH-07-068
pub type InductancePerLength<T = f64> = Quantity<Dim<P1, P1, N2, N2, Z0, Z0, Z0>, T>;

/// Capacitance per unit length, `L⁻³ M⁻¹ T⁴ I²` (F m⁻¹).
///
/// Terms: PH-07-068
pub type CapacitancePerLength<T = f64> = Quantity<Dim<N3, N1, P4, P2, Z0, Z0, Z0>, T>;

/// Mechanical strain, dimensionless.
///
/// Terms: PH-07-043, PH-07-045
pub type Strain<T = f64> = Dimensionless<T>;

/// Errors of the electrostatic models.
///
/// Terms: PH-07-001, PH-07-003, PH-07-005, PH-07-068
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElectrostaticsError {
    /// An input is outside the domain of the model (named in the message).
    InvalidParameter(&'static str),
    /// The requested state is outside the validity range of the model (named in the message).
    OutOfRange(&'static str),
}

impl fmt::Display for ElectrostaticsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidParameter(what) => write!(f, "invalid parameter: {what}"),
            Self::OutOfRange(what) => write!(f, "outside the model range: {what}"),
        }
    }
}

impl std::error::Error for ElectrostaticsError {}

impl From<ElectrostaticsError> for echo_lab::LabError {
    fn from(e: ElectrostaticsError) -> Self {
        echo_lab::LabError(e.to_string())
    }
}

pub(crate) fn positive(x: f64, what: &'static str) -> Result<f64, ElectrostaticsError> {
    if x > 0.0 && x.is_finite() {
        Ok(x)
    } else {
        Err(ElectrostaticsError::InvalidParameter(what))
    }
}

pub(crate) fn finite(x: f64, what: &'static str) -> Result<f64, ElectrostaticsError> {
    if x.is_finite() {
        Ok(x)
    } else {
        Err(ElectrostaticsError::InvalidParameter(what))
    }
}
