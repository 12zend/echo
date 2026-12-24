//! Rivers and catchment water: uniform flow, kinematic-wave runoff and unit
//! hydrographs, Green-Ampt and Philip infiltration, channel migration (curvature-driven
//! centerline motion, neck cut-off), and the Exner update for bed sediment.
//!
//! Units are SI throughout. Public quantities use `echo_core::units`; dimensionless
//! coefficients and fractional-exponent constants are kept in `f64` and documented
//! where they appear.
//!
//! Terms: PH-10-019, PH-10-028, PH-10-029, PH-10-030, PH-10-031

pub mod infiltration;
pub mod kinematic;
pub mod meander;
pub mod sediment;
pub mod uniform;

/// Errors from the river and catchment relations.
///
/// Terms: PH-10-019, PH-10-028, PH-10-029, PH-10-030, PH-10-031
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RiverError {
    /// An input is non-finite or outside the range where the relation is defined.
    OutOfRange,
    /// The grid has zero cells, or a requested time is negative.
    InvalidGrid,
    /// The centerline has too few points for the requested operation.
    TooFewPoints,
}
