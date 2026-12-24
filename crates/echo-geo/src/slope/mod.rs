//! Slope failure and rock/debris movement (T-0285).
//!
//! - [`infinite`]: factor of safety of an infinite slope (PH-13-016, card T1).
//! - [`bishop`]: simplified Bishop method for a circular slip surface (PH-13-016).
//! - [`newmark`]: Newmark sliding block under a ground acceleration (PH-13-016, card T2).
//! - [`bingham`]: uniform Bingham flow down an incline, a one-dimensional debris flow (PH-13-017, card T1).
//! - [`consolidation`]: Terzaghi one-dimensional consolidation, the series solution (PH-13-028).
//! - [`rockfall`]: free flight and impact of a rolling rock with restitution, friction and spin (PH-13-029).
//!
//! Angles are plane angles in radians and are passed as `f64` because `echo-core` has no angle
//! alias. Every other physical input and output uses the typed quantities of `echo-core::units`.
//! No physical coefficient is tuned for appearance. The constants come from the cards and the
//! defaults are given with their source at the call site.
//!
//! Terms: PH-13-016, PH-13-017, PH-13-028, PH-13-029

use std::error::Error;
use std::fmt;

use echo_core::units::{Acceleration, Dim, Quantity};
use typenum::consts::{N1, N2, P1, P2, Z0};

pub mod bingham;
pub mod bishop;
pub mod consolidation;
pub mod infinite;
pub mod newmark;
pub mod rockfall;

/// Error of the slope module: an input is outside its range, or the model does not apply.
///
/// Terms: PH-13-016, PH-13-017, PH-13-028, PH-13-029
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SlopeError(pub String);

impl fmt::Display for SlopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "slope model error: {}", self.0)
    }
}

impl Error for SlopeError {}

/// Unit weight `γ` (N m⁻³ = kg m⁻² s⁻²). Dimension of density times gravity.
///
/// Terms: PH-13-016
pub type UnitWeight<T = f64> = Quantity<Dim<N2, P1, N2, Z0, Z0, Z0, Z0>, T>;

/// Dynamic viscosity (Pa s = kg m⁻¹ s⁻¹).
///
/// Terms: PH-13-017
pub type DynamicViscosity<T = f64> = Quantity<Dim<N1, P1, N1, Z0, Z0, Z0, Z0>, T>;

/// Area per time (m² s⁻¹). Used for the consolidation coefficient `c_v` and for the flux per unit
/// width of a debris flow.
///
/// Terms: PH-13-017, PH-13-028
pub type AreaPerTime<T = f64> = Quantity<Dim<P2, Z0, N1, Z0, Z0, Z0, Z0>, T>;

/// Compressibility `m_v` (Pa⁻¹ = m kg⁻¹ s²).
///
/// Terms: PH-13-028
pub type Compressibility<T = f64> = Quantity<Dim<P1, N1, P2, Z0, Z0, Z0, Z0>, T>;

/// Standard gravity `g_n` = 9.80665 m s⁻².
///
/// Source: the defined value of standard gravity, 9.80665 m s⁻² (ISO 80000-3 and the 1901 CGPM).
/// Unverified: the text of ISO 80000-3 was not opened for this implementation.
/// It is a defined constant, not a measurement. Terms: PH-13-016
pub const STANDARD_GRAVITY: Acceleration = Acceleration::new(9.80665);

/// Returns `Ok(())` when `value` is finite and not negative.
pub(crate) fn check_non_negative(name: &str, value: f64) -> Result<(), SlopeError> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(SlopeError(format!(
            "{name} must be finite and not negative"
        )))
    }
}

/// Returns `Ok(())` when `value` is finite and strictly positive.
pub(crate) fn check_positive(name: &str, value: f64) -> Result<(), SlopeError> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(SlopeError(format!("{name} must be finite and positive")))
    }
}
