//! Seismic waves, layered travel times, elastic finite differences and fault displacement
//! (T-0284).
//!
//! The module is split into four parts:
//!
//! - [`elastic`]: isotropic elastic constants, P and S wave speeds, the Rayleigh surface-wave
//!   speed and plane-wave reflection coefficients.
//! - [`travel`]: direct, reflected and head-wave travel times in horizontally layered media by
//!   Snell's law ray tracing.
//! - [`fd`]: second-order staggered-grid finite-difference solvers for the two-dimensional SH
//!   (antiplane) and P-SV velocity-stress systems, with periodic or absorbing (sponge) boundaries
//!   and a free surface for P-SV.
//! - [`fault`]: the infinite-length screw dislocation / strike-slip fault surface displacement
//!   (`arctan`) and its finite-difference solution in a half-space.
//!
//! Sources are cited near each formula. Where the source text was not opened while writing this
//! module the value or formula is marked `unverified`; the standard elasticity relations
//! (`V_p = sqrt((lambda + 2 mu) / rho)`, `V_s = sqrt(mu / rho)`, Snell's law) are derived here
//! directly.
//!
//! Terms: PH-13-004, PH-13-005, PH-17-024

pub mod elastic;
pub mod fault;
pub mod fd;
pub mod travel;

use std::fmt;

use echo_core::units::Energy;

/// Seismic moment (N m), which has the dimension of energy (`M L^2 T^-2`).
///
/// Terms: PH-13-004
pub type SeismicMoment = Energy;

/// Error returned by the seismic module for an invalid parameter or an out-of-range request.
///
/// Terms: PH-13-004, PH-13-005
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeismicError(pub String);

impl fmt::Display for SeismicError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "seismic: {}", self.0)
    }
}

impl std::error::Error for SeismicError {}

/// Hanks & Kanamori (1979) moment-magnitude conversion constant for `M_0` in N m:
/// `M_w = (2/3) log10(M_0) - 6.07` (the value in the approved card PH-13-004; the source text
/// was not opened for this implementation, `unverified`).
///
/// Terms: PH-13-004
pub const HANKS_KANAMORI_CONSTANT: f64 = 6.07;

/// Seismic moment of a uniform slip on a fault patch: `M_0 = mu D A` (Aki, 1966; the formula is
/// also in card PH-13-004).
///
/// `mu` is the shear modulus, `slip` the average slip and `area` the fault area. The result is a
/// [`SeismicMoment`] (N m). Returns an error if any input is negative or non-finite.
///
/// Terms: PH-13-004
pub fn seismic_moment(
    mu: echo_core::units::Pressure,
    slip: echo_core::units::Length,
    area: echo_core::units::Area,
) -> Result<SeismicMoment, SeismicError> {
    let (m, d, a) = (mu.value(), slip.value(), area.value());
    if !(m.is_finite() && d.is_finite() && a.is_finite()) || m < 0.0 || d < 0.0 || a < 0.0 {
        return Err(SeismicError(
            "shear modulus, slip and area must be finite and non-negative".into(),
        ));
    }
    Ok(SeismicMoment::new(m * d * a))
}

/// Moment magnitude from a seismic moment (N m):
/// `M_w = (2/3) log10(M_0) - 6.07` (Hanks & Kanamori, 1979; card PH-13-004 value; source text
/// unverified).
///
/// Returns an error if the moment is not strictly positive.
///
/// Terms: PH-13-004
pub fn moment_magnitude(moment: SeismicMoment) -> Result<f64, SeismicError> {
    let m0 = moment.value();
    if !(m0.is_finite() && m0 > 0.0) {
        return Err(SeismicError(
            "seismic moment must be finite and positive".into(),
        ));
    }
    Ok((2.0 / 3.0) * m0.log10() - HANKS_KANAMORI_CONSTANT)
}

/// Inverse of [`moment_magnitude`]: the seismic moment (N m) of moment magnitude `mw`.
///
/// Returns an error if `mw` is not finite.
///
/// Terms: PH-13-004
pub fn moment_from_magnitude(mw: f64) -> Result<SeismicMoment, SeismicError> {
    if !mw.is_finite() {
        return Err(SeismicError("moment magnitude must be finite".into()));
    }
    Ok(SeismicMoment::new(
        10f64.powf(1.5 * (mw + HANKS_KANAMORI_CONSTANT)),
    ))
}
